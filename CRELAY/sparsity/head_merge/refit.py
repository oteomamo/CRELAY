from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from .acceptance import MergeSimulator
from .layer_choice import OwnAnswers
from .merge_core import validate_partition
from .utils import (_checkpoint_bytes, _checkpoint_file, calibration_tokens,
                    cut_passages, get_transformer_layers, load_calibration_model,
                    resolve_model_architecture)

MANIFEST = "crelay_refit.json"
MARK = "crelay_refit"
MODES = ("auto", "fitted", "output")
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf",
                   ".h5", ".msgpack", ".onnx")
OTHER_FILES = ("*.json", "*.jinja", "*.txt", "*.model", "*.tiktoken", "*.py", "LICENSE*")
TEMPLATES = "additional_chat_templates"

KEY_MEAN_WEIGHT = 0.1
ATTENTION_SHARE = 0.5
RIDGE = 0.01
MOMENT_PASSAGES = 61
OUTPUT_PASSAGES = 146
HELD_OUT_PASSAGES = 8

Clusters = Dict[int, List[List[int]]]


class RefitError(RuntimeError):
    pass


def load_clusters(cluster_dir, per_layer_k: Sequence[int], H_kv: int) -> Clusters:
    out: Clusters = {}
    for li, k in enumerate(per_layer_k):
        if int(k) >= int(H_kv):
            continue
        path = Path(cluster_dir) / f"layer_{li}_out_cluster.json"
        if not path.is_file():
            raise RefitError(
                f"[HM-Refit] the plan merges layer {li} to K={k} but {path} "
                f"does not exist")
        groups = json.loads(path.read_text())
        if isinstance(groups, dict):
            groups = groups["clusters"]
        out[li] = validate_partition(groups, H_kv, where=f"L{li}")
        if len(out[li]) != int(k):
            raise RefitError(
                f"[HM-Refit] {path} has {len(out[li])} groups, the plan says "
                f"K={k}")
    return out


def _latest_file(model_id: str, name: str) -> Optional[str]:
    if not Path(model_id).is_dir():
        try:
            from huggingface_hub import hf_hub_download
            return hf_hub_download(model_id, name)
        except Exception:
            pass
    return _checkpoint_file(model_id, name)


def _canonical(clusters) -> Dict[str, List[List[int]]]:
    return {str(li): sorted(sorted(int(h) for h in g) for g in groups)
            for li, groups in clusters.items()}


def _plan_id(made: dict) -> str:
    plan = [[int(k) for k in made["per_layer_k"]], _canonical(made["clusters"])]
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16]


def _manifest_file(model_id) -> Optional[str]:
    model_id = str(model_id)
    config = _latest_file(model_id, "config.json")
    config = json.loads(Path(config).read_text()) if config else None
    mark = config.get(MARK) if isinstance(config, dict) else None
    if mark is None:
        stray = _checkpoint_file(model_id, MANIFEST)
        if stray is None:
            return None
        raise RefitError(
            f"[HM-Refit] {stray} says that the weights next to it are refitted, "
            f"config.json does not. Restore the refitted folder's config.json, or "
            f"remove {MANIFEST} if these are ordinary weights")
    path = _latest_file(model_id, MANIFEST)
    if path is None:
        raise RefitError(
            f"[HM-Refit] {model_id} holds weights refitted to a merge plan, but "
            f"the plan is missing: there is no {MANIFEST} next to its config.json. "
            f"Copy it from the refitted folder, or use the source model")
    if _plan_id(json.loads(Path(path).read_text())) != mark:
        raise RefitError(
            f"[HM-Refit] {path} is not the plan that the weights of {model_id} "
            f"were refitted to. Copy it from the refitted folder, or refit the "
            f"source model to this plan")
    return path


def read_manifest(model_id) -> Optional[dict]:
    path = _manifest_file(model_id)
    return json.loads(Path(path).read_text()) if path else None


def check_served_plan(model_id, per_layer_k: Optional[Sequence[int]] = None,
                      cluster_dir=None) -> Optional[dict]:
    made = read_manifest(model_id)
    if made is None:
        return None
    if not per_layer_k:
        raise RefitError(
            f"[HM-Refit] {model_id} holds weights refitted to a merge plan. "
            f"They cannot be run unmerged or calibrated on. Use the source "
            f"model {made['meta']['model']}, or serve this folder with its own "
            f"plan, {_manifest_file(model_id)} (--hm-enable --hm-load-config in "
            f"the CLI, --plan in the table scripts)")
    if ([int(k) for k in per_layer_k] != made["per_layer_k"]
            or _canonical(load_clusters(cluster_dir, per_layer_k,
                                        made["meta"]["H_kv"]))
            != _canonical(made["clusters"])):
        raise RefitError(
            f"[HM-Refit] {model_id} holds weights refitted to a different "
            f"merge plan than the one to be served. Serve the plan in "
            f"{_manifest_file(model_id)}, or refit the source model "
            f"{made['meta']['model']} to this plan.")
    return made


def _planes(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.complex(x[..., :half].float(), x[..., half:].float())


def _reals(z: torch.Tensor) -> torch.Tensor:
    return torch.cat([z.real, z.imag], dim=-1)


def _heads(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    return x.view(x.shape[0], x.shape[1], -1, head_dim).transpose(1, 2)


def _attention_received(q, k, mask, scaling) -> torch.Tensor:
    score = q.float() @ k.float().repeat_interleave(
        q.shape[1] // k.shape[1], dim=1).transpose(-1, -2) * scaling
    if mask is None:
        S = score.shape[-1]
        later = torch.ones(S, S, dtype=torch.bool, device=q.device).triu(1)
        score = score.masked_fill(later, float("-inf"))
    elif mask.dtype == torch.bool:
        score = score.masked_fill(~mask[..., :k.shape[-2]], float("-inf"))
    else:
        score = score + mask[..., :k.shape[-2]]
    return score.softmax(-1).sum(2).mean(1)


class _AttentionTap(MergeSimulator):
    def __init__(self, model, clusters: Clusters, visit):
        super().__init__(model, clusters)
        self.visit = visit

    def _make_wrapper(self, orig_fn):
        def wrapper(module, query, key, value, *a, **kw):
            out = orig_fn(module, query, key, value, *a, **kw)
            li = self._mod2layer.get(id(module))
            if li is not None:
                self.hits[li] += 1
                mask = a[0] if a else kw.get("attention_mask")
                scaling = kw.get("scaling") or query.shape[-1] ** -0.5
                self.visit(li, query, key, value, out[0], mask, scaling,
                           lambda k, v: orig_fn(module, query, k, v, *a, **kw)[0])
            return out
        return wrapper


def _sweep(model, passages, clusters, visit):
    tap = _AttentionTap(model, clusters, visit)
    with tap.applied():
        for row in passages:
            model(input_ids=row[None].to(model.device), use_cache=False,
                  logits_to_keep=1)
    tap.assert_applied()


class _Raw:
    def __init__(self, attention: Dict[int, torch.nn.Module], names):
        self.out: Dict[Tuple[int, str], torch.Tensor] = {}
        self.hooks = [
            getattr(attn, name).register_forward_hook(
                lambda _m, args, out, key=(li, name): self.out.__setitem__(
                    key, (args[0] if key[1] == "o_proj" else out).clone()))
            for li, attn in attention.items() for name in names]

    def __enter__(self):
        return self.out

    def __exit__(self, *exc):
        for hook in self.hooks:
            hook.remove()
        self.out.clear()
        return False


def _why_not_fitted(model, attention, clusters, passage) -> Optional[str]:
    reasons = [f"{name} has a bias" for attn in attention.values()
               for name in ("q_proj", "k_proj", "v_proj")
               if getattr(attn, name).bias is not None]
    attended = {}

    def off(a, b):
        return float((a - b).norm() / b.norm().clamp_min(1e-12))

    def turned(z, z0, turn):
        z0 = z0 * turn
        return off(z, z0 * (z.abs().norm() / z0.abs().norm().clamp_min(1e-12)))

    with _Raw(attention, PROJECTIONS) as raw:
        def visit(li, q, k, v, out, *_):
            attended[li] = out.flatten(2).float()
            if reasons:
                return
            plain = {n: _heads(raw[li, n], v.shape[-1])
                     for n in ("q_proj", "k_proj", "v_proj")}
            q0, k0 = _planes(plain["q_proj"]), _planes(plain["k_proj"])
            turn = (_planes(k) * k0.conj()).sum(1, keepdim=True)
            turn = turn / turn.abs().clamp_min(1e-12)
            if (turned(_planes(k), k0, turn) > 0.02
                    or turned(_planes(q), q0, turn) > 0.02
                    or off(v.float(), plain["v_proj"].float()) > 0.02):
                reasons.append(f"layer {li} does more to its queries, keys or "
                               f"values than rotate them before attention")

        _sweep(model, [passage], clusters, visit)
        for li, out in attended.items():
            if off(raw[li, "o_proj"].float(), out) > 0.02:
                raise RefitError(
                    f"[HM-Refit] layer {li} of {type(model).__name__} changes the "
                    f"attention output before o_proj; this architecture cannot "
                    f"be refitted")
    return reasons[0] if reasons else None


class _Moments:
    def __init__(self):
        self.flat = self.seen = self.keys = self.key_sum = self.queries = 0.0
        self.tokens = 0

    def add(self, q, v, plain_k, received):
        B, H, S, d = v.shape
        x = v.float().transpose(1, 2).reshape(B * S, H * d)
        self.flat = self.flat + (x.T @ x).double()
        self.seen = self.seen + ((x * received.reshape(-1, 1)).T @ x).double()
        z = _planes(plain_k)[:, :, 1:].transpose(1, 2).flatten(0, 1)
        self.keys = self.keys + torch.einsum(
            "nhp,ngp->phg", z, z.conj()).to(torch.complex128)
        self.key_sum = self.key_sum + z.sum(0).to(torch.complex128)
        energy = _planes(q).abs().pow(2).sum((0, 2))
        self.queries = self.queries + energy.view(
            H, -1, energy.shape[-1]).sum(1).double()
        self.tokens += z.shape[0]


def _key_maps(m: _Moments, group: List[int]):
    mean = m.key_sum / m.tokens
    second = m.keys / m.tokens - (1.0 - KEY_MEAN_WEIGHT) * torch.einsum(
        "hp,gp->phg", mean, mean.conj())
    energy = m.queries[group]
    energy = energy.clamp_min(1e-8 * float(energy.mean()) or 1.0)
    w = (energy / energy.mean()).sqrt().T
    best = torch.linalg.eigh(
        second[:, group][:, :, group] * (w[:, :, None] * w[:, None, :]))[1][..., -1]
    store, read = best.conj() * w, best / w
    size = store.abs().pow(2).sum(-1, keepdim=True).sqrt()
    return (store / size).to(torch.complex64), (read * size).to(torch.complex64)


def _root(m: torch.Tensor, floor: float) -> Tuple[torch.Tensor, torch.Tensor]:
    e, u = torch.linalg.eigh(m)
    e = e.clamp_min(max(1e-4 * float(e.max()), floor))
    return (u * e.sqrt()) @ u.T, (u / e.sqrt()) @ u.T


def _value_maps(m: _Moments, o_proj: torch.Tensor, group: List[int],
                per_head: int, d: int):
    reads = []
    for h in group:
        block = o_proj[:, h * per_head * d:(h + 1) * per_head * d]
        block = block.reshape(-1, per_head, d).double()
        reads.append(torch.einsum("ogi,ogj->ij", block, block))
    floor = 1e-8 * max(float(r.trace()) for r in reads) / d or 1.0
    pairs = [_root(r, floor) for r in reads]
    root = torch.block_diag(*[p[0] for p in pairs])
    inverse = torch.block_diag(*[p[1] for p in pairs])
    idx = torch.cat([torch.arange(h * d, (h + 1) * d) for h in group]).to(root.device)
    cov = sum(share * c / c.diagonal().sum() for share, c in
              ((1.0 - ATTENTION_SHARE, m.flat), (ATTENTION_SHARE, m.seen)))
    top = torch.linalg.eigh(root @ cov[idx][:, idx] @ root)[1][:, -d:]
    store, read = top.T @ root, inverse @ top
    size = store.norm() / d ** 0.5
    return (store / size).float(), (read * size).float()


def _shared(maps, k: torch.Tensor, v: torch.Tensor):
    key = _reals(torch.einsum("pm,bmsp->bsp", maps["store_k"], _planes(k)))
    B, m, S, d = v.shape
    value = v.float().transpose(1, 2).reshape(B, S, m * d) @ maps["store_v"].T
    return key, value


def _fitted_kv(groups, maps, k: torch.Tensor, v: torch.Tensor):
    k2, v2 = k.clone(), v.clone()
    B, _, S, d = v.shape
    for group, fit in zip(groups, maps):
        if fit is None:
            continue
        key, value = _shared(fit, k[:, group], v[:, group])
        k2[:, group] = _reals(torch.einsum(
            "pm,bsp->bmsp", fit["read_k"], _planes(key))).to(k.dtype)
        v2[:, group] = (value @ fit["read_v"].T).view(
            B, S, len(group), d).transpose(1, 2).to(v.dtype)
    return k2, v2


class _OutputFit:
    def __init__(self, weight: torch.Tensor):
        n = weight.shape[1]
        self.weight = weight.float()
        self.xx = torch.zeros(n, n, device=weight.device)
        self.xy = torch.zeros(n, weight.shape[0], device=weight.device)

    def add(self, merged: torch.Tensor, original: torch.Tensor):
        x = merged.flatten(2).flatten(0, 1).float()
        y = original.flatten(2).flatten(0, 1).float() @ self.weight.T
        self.xx.addmm_(x.T, x)
        self.xy.addmm_(x.T, y)

    def solve(self) -> torch.Tensor:
        xx, xy = self.xx.double(), self.xy.double()
        ridge = RIDGE * xx.diagonal().mean()
        xx.diagonal().add_(ridge)
        return torch.cholesky_solve(xy + ridge * self.weight.double().T,
                                    torch.linalg.cholesky(xx)).T.float()


def _fold(w: Dict[str, torch.Tensor], groups, maps, per_head: int, d: int):
    w = {name: t.float().clone() for name, t in w.items()}
    if not any(maps):
        return w
    width = w["k_proj"].shape[1]
    k = _heads(w["k_proj"].T.reshape(1, width, -1), d).clone()
    v = _heads(w["v_proj"].T.reshape(1, width, -1), d).clone()
    q = _heads(w["q_proj"].T.reshape(1, width, -1), d).clone()
    for group, fit in zip(groups, maps):
        if fit is None:
            continue
        key, value = _shared(fit, k[:, group], v[:, group])
        k[:, group], v[:, group] = key[:, None], value[:, None]
        for j, h in enumerate(group):
            heads = slice(h * per_head, (h + 1) * per_head)
            q[:, heads] = _reals(_planes(q[:, heads]) * fit["read_k"][:, j].conj())
            for i in range(h * per_head, (h + 1) * per_head):
                cols = slice(i * d, (i + 1) * d)
                w["o_proj"][:, cols] = (w["o_proj"][:, cols]
                                        @ fit["read_v"][j * d:(j + 1) * d])
    for name, t in (("k_proj", k), ("v_proj", v), ("q_proj", q)):
        w[name] = t.transpose(1, 2).reshape(width, -1).T
    return w


def _text_loss(model, passages) -> float:
    losses = []
    for row in passages:
        row = row.to(model.device)
        logits = model(input_ids=row[None], use_cache=False).logits[0, :-1]
        losses.append(float(torch.nn.functional.cross_entropy(
            logits.float(), row[1:].to(logits.device))))
    return sum(losses) / len(losses)


class _Source:
    def __init__(self, model_id: str):
        config = _checkpoint_file(str(model_id), "config.json")
        if config is None:
            raise RefitError(f"[HM-Refit] no local copy of {model_id} found")
        self.folder = Path(config).parent
        index = self.folder / "model.safetensors.index.json"
        single = self.folder / "model.safetensors"
        if index.is_file() and single.is_file():
            raise RefitError(
                f"[HM-Refit] {self.folder} holds two sets of weights, "
                f"{single.name} and the shards of {index.name}; keep one of them")
        if index.is_file():
            self.shard_of = json.loads(index.read_text())["weight_map"]
        elif single.is_file():
            from safetensors import safe_open
            with safe_open(single, framework="pt") as f:
                self.shard_of = {key: single.name for key in f.keys()}
        else:
            raise RefitError(
                f"[HM-Refit] {self.folder} has no safetensors weights; convert "
                f"the checkpoint to safetensors first")

    def keys_by_name(self, model) -> Dict[str, str]:
        rename = getattr(model, "_checkpoint_conversion_mapping", None) or {}
        out = {}
        for key in self.shard_of:
            name = key
            for pattern, new in rename.items():
                name, hit = re.subn(pattern, new, name)
                if hit:
                    break
            out[name] = key
        return out

    def read(self, key: str) -> torch.Tensor:
        from safetensors import safe_open
        with safe_open(self.folder / self.shard_of[key], framework="pt") as f:
            return f.get_tensor(key)

    def write(self, out_dir: Path, new: Dict[str, torch.Tensor], manifest: dict):
        from safetensors import safe_open
        from safetensors.torch import save_file

        out_dir.parent.mkdir(parents=True, exist_ok=True)
        part = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.", dir=out_dir.parent))
        try:
            for path in sorted(self.folder.iterdir()):
                if (path.is_file() and path.suffix not in WEIGHT_SUFFIXES
                        and path.name not in ("params.json", MANIFEST)):
                    shutil.copyfile(path, part / path.name)
            if (self.folder / TEMPLATES).is_dir():
                shutil.copytree(self.folder / TEMPLATES, part / TEMPLATES,
                                copy_function=shutil.copyfile)
            config = json.loads((part / "config.json").read_text())
            for level in (config, config.get("text_config")):
                if isinstance(level, dict):
                    level[MARK] = _plan_id(manifest)
            (part / "config.json").write_text(json.dumps(config, indent=2) + "\n")
            (part / MANIFEST).write_text(json.dumps(manifest, indent=1))
            mode = (part / "config.json").stat().st_mode & 0o777
            for shard in sorted(set(self.shard_of.values())):
                changed = {k: t for k, t in new.items() if self.shard_of[k] == shard}
                if not changed:
                    shutil.copyfile(self.folder / shard, part / shard)
                    continue
                with safe_open(self.folder / shard, framework="pt") as f:
                    tensors = {k: f.get_tensor(k) for k in f.keys()}
                    metadata = f.metadata()
                tensors.update(changed)
                save_file(tensors, part / shard, metadata=metadata)
                (part / shard).chmod(mode)
            part.chmod(0o755)
            part.rename(out_dir)
        except BaseException:
            shutil.rmtree(part, ignore_errors=True)
            raise


def _attention_to_refit(model, clusters: Clusters) -> Dict[int, torch.nn.Module]:
    if getattr(model.config, "quantization_config", None):
        raise RefitError("[HM-Refit] the checkpoint is quantized; refit the "
                         "unquantized model")
    layers = get_transformer_layers(model)
    if layers is None:
        raise RefitError(f"[HM-Refit] no decoder layers found on "
                         f"{type(model).__name__}")
    out = {}
    for li in sorted(clusters):
        attn = getattr(layers[li], "self_attn", None)
        bad = [n for n in PROJECTIONS
               if type(getattr(attn, n, None)) is not torch.nn.Linear]
        if bad:
            raise RefitError(
                f"[HM-Refit] layer {li} of {type(model).__name__} has no plain "
                f"linear {', '.join(bad)}; this architecture cannot be refitted")
        if any(getattr(attn, n).weight.is_meta for n in PROJECTIONS):
            raise RefitError(
                f"[HM-Refit] layer {li} does not fit on the visible GPUs and "
                f"was offloaded; free their memory or use more of them")
        out[li] = attn
    return out


def _source_id(model_id: str) -> dict:
    folder = Path(model_id)
    if not folder.is_dir():
        try:
            from huggingface_hub import snapshot_download
            snapshot_download(model_id, allow_patterns=list(OTHER_FILES))
        except Exception:
            pass
        config = _checkpoint_file(model_id, "config.json")
        return dict(model=model_id, version=Path(config).parent.name if config else None)
    files = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
             for p in sorted(folder.glob("*.safetensors"))]
    small = {p for pattern in (*OTHER_FILES, f"{TEMPLATES}/*") for p in folder.glob(pattern)}
    files += [(p.name, hashlib.sha256(p.read_bytes()).hexdigest())
              for p in sorted(small) if p.is_file()]
    return dict(model=str(folder.resolve()),
                version=hashlib.sha256(json.dumps(files).encode()).hexdigest()[:16])


def _text_id(text_file: Optional[str]) -> str:
    if not text_file:
        return "wikitext-2-raw-v1"
    digest = hashlib.sha256(Path(text_file).read_bytes()).hexdigest()[:16]
    return f"{Path(text_file).name} sha256:{digest}"


def check_target(out_dir, model_id) -> Path:
    out_dir = Path(out_dir).resolve()
    if Path(model_id).is_dir() and out_dir == Path(model_id).resolve():
        raise RefitError(f"[HM-Refit] {out_dir} is the source model; name another folder")
    if out_dir.exists() and not (out_dir.is_dir() and not any(out_dir.iterdir())):
        if out_dir.is_dir() and read_manifest(out_dir):
            return out_dir
        raise RefitError(f"[HM-Refit] {out_dir} exists and is not a refitted model; "
                         f"delete it or use another folder")
    room = out_dir.parent
    while not room.exists():
        room = room.parent
    if out_dir.is_mount() or not os.access(room, os.W_OK | os.X_OK):
        raise RefitError(
            f"[HM-Refit] cannot create {out_dir}: "
            + ("it is a mount point; name a folder inside it" if out_dir.is_mount()
               else f"no permission to write to {room}"))
    if out_dir == Path.cwd():
        raise RefitError(f"[HM-Refit] {out_dir} is the current folder; name another one")
    free = shutil.disk_usage(room).free
    needed = 1.05 * (_checkpoint_bytes(str(model_id)) or 0)
    if free < needed:
        raise RefitError(
            f"[HM-Refit] {room} has {free / 2**30:.1f} GiB free; the refitted "
            f"checkpoint needs {needed / 2**30:.1f} GiB")
    return out_dir


def _already_made(out_dir: Path, request: dict) -> Optional[dict]:
    made = read_manifest(out_dir) if out_dir.is_dir() else None
    if not made or made["refit"]["request"] != request:
        return None
    print(f"[HM-Refit] {out_dir} was already made for this model, plan, text and mode; "
          f"using it", flush=True)
    return made


def refit_checkpoint(model_id: str, per_layer_k: Sequence[int], clusters: Clusters,
                     out_dir, mode: str = "auto", text_file: Optional[str] = None,
                     device: str = "cuda:0", plan_mode: Optional[str] = None) -> dict:
    if mode not in MODES:
        raise ValueError(f"[HM-Refit] mode {mode!r} is not one of {MODES}")
    if read_manifest(model_id):
        raise RefitError(f"[HM-Refit] {model_id} is already refitted; start from "
                         f"the source model")
    if not clusters:
        raise RefitError("[HM-Refit] the plan merges no layer; nothing to refit")
    clusters = {int(li): [sorted(int(h) for h in g) for g in groups]
                for li, groups in clusters.items()}
    request = dict(_source_id(str(model_id)), per_layer_k=[int(k) for k in per_layer_k],
                   clusters=_canonical(clusters), mode=mode, text=_text_id(text_file))

    out_dir = check_target(out_dir, model_id)
    if out_dir.exists() and any(out_dir.iterdir()):
        made = _already_made(out_dir, request)
        if made:
            return made
        raise RefitError(f"[HM-Refit] {out_dir} exists and was not made for this "
                         f"model, plan, text and mode; delete it or use another folder")

    t0 = time.time()
    model, tokenizer, dtype = load_calibration_model(model_id, device=device)
    check_target(out_dir, model_id)
    return _refit_loaded(model, tokenizer, dtype, clusters, out_dir, mode,
                         text_file, request, t0, plan_mode)


@torch.no_grad()
def _refit_loaded(model, tokenizer, dtype, clusters, out_dir, mode, text_file,
                  request, t0, plan_mode=None) -> dict:
    H_q, H_kv, n_layers = resolve_model_architecture(model)
    per_head = H_q // H_kv
    attention = _attention_to_refit(model, clusters)
    d = next(iter(attention.values())).k_proj.out_features // H_kv
    per_layer_k = request["per_layer_k"]
    if len(per_layer_k) != n_layers or any(
            per_layer_k[li] != len(clusters.get(li, range(H_kv)))
            for li in range(n_layers)):
        raise RefitError("[HM-Refit] the K of each layer and the groups describe "
                         "different plans")
    for li, groups in clusters.items():
        validate_partition(groups, H_kv, where=f"L{li}")

    source = _Source(request["model"])
    names = {id(p): name for name, p in model.named_parameters()}
    keys = source.keys_by_name(model)
    where = {}
    for li, attn in attention.items():
        for proj in PROJECTIONS:
            name = names[id(getattr(attn, proj).weight)]
            if name not in keys:
                raise RefitError(f"[HM-Refit] {name} is not in the checkpoint "
                                 f"files of {request['model']}")
            where[li, proj] = keys[name]

    text = calibration_tokens(tokenizer, text_file)
    held_out = cut_passages(tokenizer, calibration_tokens(tokenizer, text_file, True),
                            HELD_OUT_PASSAGES)
    output_text = cut_passages(tokenizer, text, OUTPUT_PASSAGES)
    moment_text = cut_passages(tokenizer, text, MOMENT_PASSAGES)
    if len(output_text) < OUTPUT_PASSAGES:
        print(f"[HM-Refit][WARN] the text gives {len(output_text)} passages of "
              f"{output_text.shape[1]} tokens; {OUTPUT_PASSAGES} are the default",
              flush=True)

    why = _why_not_fitted(model, attention, clusters, moment_text[0])
    if mode == "fitted" and why:
        raise RefitError(f"[HM-Refit] shared keys and values cannot be fitted on "
                         f"this model: {why}. Use mode 'output'.")
    fitted = mode != "output" and why is None
    print(f"[HM-Refit] {len(clusters)} merged layers; "
          + ("fitting the shared keys and values and the output projections"
             if fitted else "keeping the mean and refitting the output projections")
          + (f" ({why})" if why and mode == "auto" else ""), flush=True)

    own = OwnAnswers(model, tokenizer)
    maps = {li: [None] * len(groups) for li, groups in clusters.items()}
    if fitted:
        moments = {li: _Moments() for li in clusters}
        with _Raw(attention, ("k_proj",)) as raw:
            _sweep(model, moment_text, clusters,
                   lambda li, q, k, v, _out, mask, scaling, _again: moments[li].add(
                       q, v, _heads(raw[li, "k_proj"], d),
                       _attention_received(q, k, mask, scaling)))
        for li, groups in clusters.items():
            for j, group in enumerate(groups):
                if len(group) < 2:
                    continue
                store_k, read_k = _key_maps(moments[li], group)
                store_v, read_v = _value_maps(
                    moments[li], attention[li].o_proj.weight.float(), group,
                    per_head, d)
                maps[li][j] = dict(store_k=store_k, read_k=read_k,
                                   store_v=store_v, read_v=read_v)
        del moments

    fits = {li: _OutputFit(attn.o_proj.weight) for li, attn in attention.items()}
    plain = MergeSimulator(model, clusters)

    def visit(li, _q, k, v, out, _mask, _scaling, again):
        merged = (_fitted_kv(clusters[li], maps[li], k, v) if fitted
                  else plain._merge_kv(li, k, v))
        fits[li].add(again(*merged), out)

    _sweep(model, output_text, clusters, visit)

    loss = {"unmerged": _text_loss(model, held_out)}
    with plain.applied():
        loss["merged"] = _text_loss(model, held_out)

    new = {}
    for li, attn in attention.items():
        old = {proj: source.read(where[li, proj]) for proj in PROJECTIONS}
        ready = {proj: t.to(attn.o_proj.weight.device) for proj, t in old.items()}
        ready["o_proj"] = fits.pop(li).solve()
        for proj, t in _fold(ready, clusters[li], maps[li], per_head, d).items():
            if proj != "o_proj" and not fitted:
                continue
            t = t.to(old[proj].dtype)
            if not torch.isfinite(t).all():
                raise RefitError(f"[HM-Refit] layer {li}: {proj} came out "
                                 f"non-finite; nothing was written")
            getattr(attn, proj).weight.copy_(t)
            new[where[li, proj]] = t.contiguous().cpu()

    with plain.applied():
        loss["refitted"] = _text_loss(model, held_out)
    print("[HM-Refit] held-out text loss: "
          + ", ".join(f"{name} {x:.4f}" for name, x in loss.items()), flush=True)
    if not loss["refitted"] < loss["merged"]:
        raise RefitError("[HM-Refit] the refit does not lower the held-out loss of "
                         "the merged model; nothing was written")
    check = own.check(plain, "[HM-Refit]", "after the refit")

    total = n_layers * H_kv
    manifest = dict(
        meta=dict(name=out_dir.name, model=request["model"], method="refit",
                  mode=plan_mode or "unknown", H_q=H_q, H_kv=H_kv, n_layers=n_layers,
                  achieved=1.0 - sum(per_layer_k) / total),
        per_layer_k=per_layer_k,
        clusters={str(li): groups for li, groups in clusters.items()},
        refit=dict(mode="fitted" if fitted else "output", request=request,
                   calibration_dtype=str(dtype),
                   passages=[len(moment_text) if fitted else 0, len(output_text)],
                   held_out_loss={k: round(x, 5) for k, x in loss.items()}, check=check,
                   changed=sorted(new), created=time.strftime("%Y-%m-%dT%H:%M:%S")))
    try:
        source.write(out_dir, new, manifest)
    except OSError:
        made = _already_made(out_dir, request)
        if made:
            return made
        raise
    print(f"[HM-Refit] wrote {out_dir} ({time.time() - t0:.0f}s)", flush=True)
    return manifest
