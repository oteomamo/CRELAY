import os
from collections import OrderedDict

import torch

_INSTALLED = False

_KEEP_RATIO = float(os.environ.get("CRELAY_SNAPKV_KEEP_RATIO", "0.2"))
_WINDOW = int(os.environ.get("CRELAY_SNAPKV_WINDOW", "32"))
_DEBUG = os.environ.get("CRELAY_SNAPKV_DEBUG", "0") == "1"
_KV_KEEP = float(os.environ.get("CRELAY_KV_KEEP_RATIO", "0.75"))
_H2O_RECENT_SHARE = float(os.environ.get("CRELAY_H2O_RECENT_SHARE", "0.5"))
_SINK_BLOCKS = int(os.environ.get("CRELAY_RECENT_SINK_BLOCKS", "0"))
_H2O_QTILE = 512
_POLICIES = ("snapkv", "recent", "h2o")
_POLICY = "snapkv"

_n_frozen = 0
_step = 0
_kept_fracs = []

_row_req_ids = []
_scores = OrderedDict()
_frozen = OrderedDict()
_warned_sliding = False
_dbg_limits = set()
_slide_counts = {}
_STATE_CAP = 4096


def _cdiv(a, b):
    return (a + b - 1) // b


def _purge(d):
    while len(d) > _STATE_CAP:
        d.popitem(last=False)


def _head_groups(layer, num_q_heads, num_kv_heads):
    cached = getattr(layer, "_crelay_snapkv_groups", None)
    if cached is not None:
        return cached
    routing = getattr(layer, "_hm_routing", None)
    if routing is not None:
        q_head_map, group_starts, group_sizes = (t.tolist() for t in routing[:3])
        groups = {c: q_head_map[s:s + n]
                  for c, (s, n) in enumerate(zip(group_starts, group_sizes))}
    else:
        g = num_q_heads // num_kv_heads
        groups = {}
        for h in range(num_q_heads):
            groups.setdefault(h // g, []).append(h)
    out = [(j, torch.tensor(hs, dtype=torch.long)) for j, hs in sorted(groups.items())]
    layer._crelay_snapkv_groups = out
    return out


def _score_prefill_rows(self, layer, query, kv_cache, meta):
    global _warned_sliding
    if meta.max_query_len <= 1:
        return
    sw = getattr(self, "sliding_window", None)
    if sw is not None and sw != (-1, -1):
        if not _warned_sliding:
            print("[SNAPKV] sliding-window layer seen; it is not scored and "
                  "is compacted only where its window cannot bind.")
            _warned_sliding = True
        return

    qsl = meta.query_start_loc.cpu().tolist()
    seq_lens = meta.seq_lens.cpu().tolist()
    n_rows = min(len(qsl) - 1, len(seq_lens), len(_row_req_ids))
    bs = kv_cache.shape[2]
    key_cache = None

    for i in range(n_rows):
        qlen = qsl[i + 1] - qsl[i]
        if qlen <= 1:
            continue
        rid = _row_req_ids[i]
        if rid in _frozen:
            del _frozen[rid]
            _scores.pop(rid, None)
        seq = seq_lens[i]
        nb = _cdiv(seq, bs)
        if _POLICY == "recent":
            _scores[rid] = {"seq_len": seq, "s": None}
            _scores.move_to_end(rid)
            continue
        if key_cache is None:
            key_cache = kv_cache.select(1, 0)
        blocks = meta.block_table[i, :nb].long()
        K = key_cache.index_select(0, blocks).flatten(0, 1)[:seq]

        if _POLICY == "h2o":
            _accumulate_h2o(rid, self, layer, query[qsl[i]:qsl[i + 1]], K,
                            seq, nb, bs, kv_cache.shape[3])
            continue

        w = min(_WINDOW, qlen)
        q_win = query[qsl[i + 1] - w:qsl[i + 1]]
        pos = torch.arange(seq, device=q_win.device)
        qpos = torch.arange(seq - w, seq, device=q_win.device)
        mask = pos[None, :] > qpos[:, None]

        scores = torch.zeros(seq, dtype=torch.float32, device=q_win.device)
        for j, q_heads in _head_groups(layer, query.shape[1], kv_cache.shape[3]):
            q_g = q_win[:, q_heads.to(q_win.device)]
            logits = torch.einsum("wgd,sd->wgs", q_g.float(),
                                  K[:, j].float()) * self.scale
            logits.masked_fill_(mask[:, None, :], float("-inf"))
            scores += logits.softmax(dim=-1).sum(dim=(0, 1))

        pad = nb * bs - seq
        if pad:
            scores = torch.nn.functional.pad(scores, (0, pad))
        block_scores = scores.view(nb, bs).sum(dim=1).cpu()

        ent = _scores.get(rid)
        if ent is None or ent["seq_len"] != seq:
            _scores[rid] = {"seq_len": seq, "s": block_scores}
            _scores.move_to_end(rid)
        else:
            ent["s"] = ent["s"] + block_scores
    _purge(_scores)


def _accumulate_h2o(rid, impl, layer, q_chunk, K, seq, nb, bs, num_kv_heads):
    qlen = q_chunk.shape[0]
    dev = q_chunk.device
    pos = torch.arange(seq, device=dev)
    Kf = K.float()
    scores = torch.zeros(seq, dtype=torch.float32, device=dev)
    groups = _head_groups(layer, q_chunk.shape[1], num_kv_heads)
    for t0 in range(0, qlen, _H2O_QTILE):
        q_t = q_chunk[t0:t0 + _H2O_QTILE].float()
        qpos = torch.arange(seq - qlen + t0, seq - qlen + t0 + q_t.shape[0],
                            device=dev)
        mask = pos[None, :] > qpos[:, None]
        for j, q_heads in groups:
            logits = torch.einsum("tgd,sd->tgs", q_t[:, q_heads.to(dev)],
                                  Kf[:, j]) * impl.scale
            logits.masked_fill_(mask[:, None, :], float("-inf"))
            scores += logits.softmax(dim=-1).sum(dim=(0, 1))
    pad = nb * bs - seq
    if pad:
        scores = torch.nn.functional.pad(scores, (0, pad))
    block_scores = scores.view(nb, bs).sum(dim=1).cpu()

    ent = _scores.get(rid)
    if ent is not None and ent["step"] == _step:
        ent["s"] = ent["s"] + block_scores
    elif ent is not None and ent["seq_len"] == seq - qlen:
        prev = torch.nn.functional.pad(ent["s"], (0, nb - ent["s"].numel()))
        _scores[rid] = {"seq_len": seq, "s": prev + block_scores, "step": _step}
    else:
        _scores[rid] = {"seq_len": seq, "s": block_scores, "step": _step}
    _scores.move_to_end(rid)
    _purge(_scores)


def _freeze(rid, bs):
    global _n_frozen
    ent = _scores.pop(rid)
    prompt_len = ent["seq_len"]
    nb_prompt = _cdiv(prompt_len, bs)
    if _POLICY == "snapkv":
        boundary = max(0, (prompt_len - _WINDOW) // bs)
        tail = nb_prompt - boundary
        budget = max(tail, int(round(_KEEP_RATIO * nb_prompt)))
    else:
        budget = max(1, int(round(_KV_KEEP * nb_prompt)))
        sink = min(_SINK_BLOCKS, budget - 1) if _POLICY == "recent" else 0
        recent = budget - sink if _POLICY == "recent" else \
            max(1, int(round(_H2O_RECENT_SHARE * budget)))
        boundary = nb_prompt - recent
        tail = recent
    hh = budget - tail
    if _POLICY == "recent":
        kept = list(range(min(sink, boundary)))
    elif hh > 0 and boundary > 0:
        cand = ent["s"][:boundary]
        kept = sorted(torch.topk(cand, min(hh, boundary)).indices.tolist())
    else:
        kept = []
    _frozen[rid] = {"boundary": boundary, "kept": kept, "n_prompt": nb_prompt}
    _frozen.move_to_end(rid)
    _purge(_frozen)
    _n_frozen += 1
    _kept_fracs.append((len(kept) + tail) / nb_prompt)
    if _DEBUG:
        print(f"[SNAPKV] {_POLICY} freeze req={rid[:16]} prompt={prompt_len}t/"
              f"{nb_prompt}b kept={len(kept)}+tail{tail} = "
              f"{(len(kept)+tail)/nb_prompt:.0%}")


def _layer_window(impl):
    sw = getattr(impl, "sliding_window", None)
    if sw is None or sw == (-1, -1):
        return None
    return sw[0] + 1


def _apply_selection(meta, bs, limit=None):
    if not _frozen and not _scores:
        return None
    views = getattr(meta, "_crelay_snapkv_views", None)
    if views is None:
        views = meta._crelay_snapkv_views = {}
    if limit in views:
        return views[limit]
    views[limit] = None

    qsl = meta.query_start_loc.cpu().tolist()
    seq_lens = meta.seq_lens.cpu().tolist()
    n_rows = min(len(qsl) - 1, len(seq_lens), len(_row_req_ids))

    todo = []
    for i in range(n_rows):
        if qsl[i + 1] - qsl[i] != 1:
            continue
        rid = _row_req_ids[i]
        if rid not in _frozen and rid in _scores:
            _freeze(rid, bs)
        if rid in _frozen and (limit is None or seq_lens[i] <= limit):
            todo.append((i, rid))
    if limit is not None:
        n_dec = sum(1 for i in range(n_rows) if qsl[i + 1] - qsl[i] == 1)
        c = _slide_counts.setdefault(limit, [0, 0])
        c[0] += len(todo)
        c[1] += n_dec
    if _DEBUG and limit is not None and limit not in _dbg_limits:
        if n_dec:
            _dbg_limits.add(limit)
            print(f"[SNAPKV] sliding window={limit}: compacting {len(todo)} "
                  f"of {n_dec} decode rows (longer rows keep the full table)")
    if not todo:
        return None

    bt = meta.block_table.clone()
    sl = meta.seq_lens.clone()
    for i, rid in todo:
        f = _frozen[rid]
        seq = seq_lens[i]
        nb_cur = _cdiv(seq, bs)
        if nb_cur <= f["boundary"]:
            continue
        idx = f["kept"] + list(range(f["boundary"], nb_cur))
        src = bt[i, torch.tensor(idx, dtype=torch.long, device=bt.device)]
        bt[i, :len(idx)] = src
        sl[i] = len(f["kept"]) * bs + (seq - f["boundary"] * bs)
    views[limit] = (bt, sl)
    return views[limit]


def selection_stats():
    fracs = list(_kept_fracs)
    _kept_fracs.clear()
    return _n_frozen, (sum(fracs) / len(fracs) if fracs else None)


def install_snapkv_patch(verbose=True, policy="snapkv"):
    global _INSTALLED, _POLICY
    policy = policy.lower()
    if policy not in _POLICIES:
        raise ValueError(f"unknown KV selection policy {policy!r}; "
                         f"expected one of {_POLICIES}")
    if _INSTALLED:
        if policy != _POLICY:
            raise RuntimeError(f"KV selection already installed as {_POLICY!r}, "
                               f"cannot switch to {policy!r} in one process")
        return True
    if policy != "snapkv" and not (0 < _KV_KEEP <= 1 and 0 <= _H2O_RECENT_SHARE <= 1):
        raise ValueError(f"CRELAY_KV_KEEP_RATIO={_KV_KEEP} must lie in (0, 1] and "
                         f"CRELAY_H2O_RECENT_SHARE={_H2O_RECENT_SHARE} in [0, 1]")
    _POLICY = policy

    from vllm.v1.attention.backends import triton_attn as _ta
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    _orig_forward = _ta.TritonAttentionImpl.forward
    _orig_prepare = GPUModelRunner._prepare_inputs

    def _prepare_inputs(self, scheduler_output):
        out = _orig_prepare(self, scheduler_output)
        global _row_req_ids, _step
        _row_req_ids = list(self.input_batch.req_ids)
        _step += 1
        return out

    def _forward(self, layer, query, key, value, kv_cache, attn_metadata,
                 output=None, output_scale=None, output_block_scale=None):
        if attn_metadata is None:
            return _orig_forward(self, layer, query, key, value, kv_cache,
                                 attn_metadata, output=output,
                                 output_scale=output_scale,
                                 output_block_scale=output_block_scale)
        view = _apply_selection(attn_metadata, kv_cache.shape[2],
                                _layer_window(self))
        if view is not None:
            saved = attn_metadata.block_table, attn_metadata.seq_lens
            attn_metadata.block_table, attn_metadata.seq_lens = view
        try:
            out = _orig_forward(self, layer, query, key, value, kv_cache,
                                attn_metadata, output=output,
                                output_scale=output_scale,
                                output_block_scale=output_block_scale)
        finally:
            if view is not None:
                attn_metadata.block_table, attn_metadata.seq_lens = saved
        _score_prefill_rows(self, layer, query, kv_cache, attn_metadata)
        return out

    GPUModelRunner._prepare_inputs = _prepare_inputs
    _ta.TritonAttentionImpl.forward = _forward
    _INSTALLED = True
    if verbose:
        if _POLICY == "snapkv":
            print(f"[SNAPKV] installed: keep_ratio={_KEEP_RATIO} "
                  f"window={_WINDOW} tokens, block-granular, layer-aggregated")
        else:
            share = 1.0 if _POLICY == "recent" else _H2O_RECENT_SHARE
            print(f"[SNAPKV] installed: policy={_POLICY} keep_ratio={_KV_KEEP} "
                  f"recent_share={share}, block-granular, layer-aggregated")
    return True


def sliding_stats():
    out = {w: tuple(c) for w, c in _slide_counts.items()}
    _slide_counts.clear()
    return out


__all__ = ["install_snapkv_patch", "selection_stats", "sliding_stats"]
