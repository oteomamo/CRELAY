from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple


class NotAPartition(ValueError):
    pass


def validate_partition(clusters: Sequence[Sequence[int]], H_kv: int,
                       where: str = "") -> List[List[int]]:
    out = [[int(h) for h in c] for c in clusters if len(c)]
    seen = [h for c in out for h in c]
    if sorted(seen) != list(range(int(H_kv))):
        missing = sorted(set(range(int(H_kv))) - set(seen))
        dupes = sorted({h for h in seen if seen.count(h) > 1})
        tag = f" at {where}" if where else ""
        raise NotAPartition(
            f"[merge_core] clusters must partition range({H_kv}){tag}; got "
            f"{len(seen)} entries, missing={missing}, duplicated={dupes}")
    return out


def mixing_weights(clusters: Sequence[Sequence[int]], H_kv: int,
                   rows: Optional[Sequence[Sequence[float]]] = None,
                   layer_idx: Optional[int] = None
                   ) -> List[List[float]]:
    K = len(clusters)
    W = [[0.0] * int(H_kv) for _ in range(K)]
    for k, members in enumerate(clusters):
        if not members:
            continue
        if rows is None:
            w = 1.0 / float(len(members))
            for h in members:
                W[k][int(h)] = w
            continue
        ws = rows[k]
        if len(ws) != len(members) or any(x < 0 for x in ws):
            raise ValueError(
                f"[merge_core] layer {layer_idx} cluster {k}: bad weight row "
                f"{ws} for members {list(members)}")
        s = float(sum(ws))
        if s <= 0:
            raise ValueError(
                f"[merge_core] layer {layer_idx} cluster {k}: weights sum to {s}")
        for h, x in zip(members, ws):
            W[k][int(h)] = float(x) / s
    return W


def routing_tables(clusters: Sequence[Sequence[int]], H_q: int, H_kv: int
                   ) -> Tuple[List[int], List[int], List[int], int]:
    H_q, H_kv = int(H_q), int(H_kv)
    if H_kv <= 0 or H_q % H_kv:
        raise ValueError(
            f"[merge_core] H_q={H_q} must be divisible by H_kv={H_kv} (this is "
            f"the model's own GQA property, not a CRELAY restriction)")
    clusters = validate_partition(clusters, H_kv, where="routing_tables")
    G = H_q // H_kv

    q_head_map: List[int] = []
    group_starts: List[int] = []
    group_sizes: List[int] = []
    for cl in clusters:
        group_starts.append(len(q_head_map))
        heads = [kv * G + j for kv in sorted(cl) for j in range(G)]
        q_head_map.extend(heads)
        group_sizes.append(len(heads))

    if sorted(q_head_map) != list(range(H_q)):
        raise ValueError(
            "[merge_core] q_head_map must be a permutation of range(H_q); every "
            "query head is computed exactly once")
    return q_head_map, group_starts, group_sizes, max(group_sizes)


def lane_efficiency(group_sizes: Sequence[int]) -> float:
    sizes = [int(s) for s in group_sizes if s]
    if not sizes:
        return 0.0
    pad = 1 << (max(sizes) - 1).bit_length()
    return sum(sizes) / float(len(sizes) * pad)


def balance(clusters: Sequence[Sequence[int]]) -> float:
    sizes = [len(c) for c in clusters if len(c)]
    if len(sizes) <= 1:
        return 1.0
    return min(sizes) / float(max(sizes))


def resolve_layer_plan(layer_idx: int, K_global: int,
                       clusters_global: Optional[Sequence[Sequence[int]]],
                       H_q_local: int, H_kv_local: int,
                       H_q_total: int, H_kv_total: int,
                       tp_size: int, tp_rank: int):
    if K_global >= H_kv_total:
        return H_kv_local, None, False

    if H_kv_local * tp_size != H_kv_total:
        raise ValueError(
            f"[merge_core] L{layer_idx}: tp_size={tp_size} > H_kv={H_kv_total}, "
            f"so KV heads are REPLICATED across ranks "
            f"(num_kv_heads_local={H_kv_local}). Head merge has no valid "
            f"per-rank partition in this regime. Use tp_size <= {H_kv_total}.")
    if H_q_local * tp_size != H_q_total:
        raise ValueError(
            f"[merge_core] L{layer_idx}: H_q_local={H_q_local} * tp={tp_size} "
            f"!= H_q_total={H_q_total}; unexpected query-head sharding.")

    if not clusters_global:
        raise ValueError(
            f"[merge_core] L{layer_idx}: per_layer_k says K={K_global} < H_kv="
            f"{H_kv_total} but there is no layer_{layer_idx}_out_cluster.json "
            f"in the cluster directory. CRELAY will not substitute a synthetic "
            f"contiguous partition for the calibrated one. Regenerate the plan, "
            f"or set per_layer_k[{layer_idx}]={H_kv_total} to leave the layer "
            f"alone.")

    clusters = validate_partition(clusters_global, H_kv_total,
                                  where=f"L{layer_idx}")

    mine: List[List[int]] = []
    for c in clusters:
        owners = {h // H_kv_local for h in c}
        if len(owners) > 1:
            raise ValueError(
                f"[merge_core] L{layer_idx}: cluster {sorted(c)} straddles TP "
                f"rank boundaries (H_kv_local={H_kv_local}, tp_size={tp_size}); "
                f"it spans ranks {sorted(owners)}. Re-cluster with "
                f"tp_size={tp_size} so merges stay inside one rank's KV slice.")
        if owners.pop() == tp_rank:
            mine.append(sorted(h - tp_rank * H_kv_local for h in c))

    local_flat = sorted(h for c in mine for h in c)
    if local_flat != list(range(H_kv_local)):
        raise ValueError(
            f"[merge_core] L{layer_idx}: rank {tp_rank} clusters do not "
            f"partition its local slice range({H_kv_local}): got {local_flat}")

    K_local = len(mine)
    return K_local, mine, (K_local < H_kv_local)


def reference_merged_attention(q, k, v, clusters, scaling=None, causal=True):
    import torch

    H_q, S, D = q.shape
    H_kv = k.shape[0]
    cl = validate_partition(clusters, H_kv, where="reference_merged_attention")
    if H_q % H_kv:
        raise ValueError(f"[merge_core] H_q={H_q} not divisible by H_kv={H_kv}")
    G = H_q // H_kv
    if scaling is None:
        scaling = float(D) ** -0.5

    km, vm = k.clone(), v.clone()
    for members in cl:
        if len(members) > 1:
            idx = torch.tensor(members, device=k.device, dtype=torch.long)
            km[idx] = k[idx].mean(dim=0, keepdim=True).to(km.dtype)
            vm[idx] = v[idx].mean(dim=0, keepdim=True).to(vm.dtype)

    ke = km.repeat_interleave(G, dim=0) if G > 1 else km
    ve = vm.repeat_interleave(G, dim=0) if G > 1 else vm

    scores = torch.matmul(q.float(), ke.float().transpose(-1, -2)) * scaling
    if causal:
        mask = torch.triu(torch.ones(S, S, device=q.device, dtype=torch.bool), 1)
        scores = scores.masked_fill(mask, float("-inf"))
    return torch.matmul(torch.softmax(scores, dim=-1), ve.float())


def apply_mixing(k, v, clusters, H_kv=None, rows=None):
    import torch

    H_kv = int(H_kv if H_kv is not None else k.shape[0])
    W = mixing_weights(validate_partition(clusters, H_kv), H_kv, rows=rows)
    Wt = torch.tensor(W, device=k.device, dtype=k.dtype)
    return (torch.einsum("kh,hsd->ksd", Wt, k),
            torch.einsum("kh,hsd->ksd", Wt, v))


@dataclass(frozen=True)
class LayerMerge:
    layer_idx: int
    clusters: Tuple[Tuple[int, ...], ...]
    H_q: int
    H_kv: int

    @property
    def K(self) -> int:
        return len(self.clusters)

    @property
    def reduction(self) -> float:
        return 1.0 - self.K / float(self.H_kv)

    def mixing(self, rows=None) -> List[List[float]]:
        return mixing_weights([list(c) for c in self.clusters], self.H_kv,
                              rows=rows, layer_idx=self.layer_idx)

    def routing(self):
        return routing_tables([list(c) for c in self.clusters], self.H_q,
                              self.H_kv)

    @property
    def lane_efficiency(self) -> float:
        return lane_efficiency([len(c) for c in self.clusters])

    def describe(self) -> str:
        return (f"L{self.layer_idx}: K={self.K}/{self.H_kv} "
                f"({self.reduction:.0%} fewer KV heads), "
                f"sizes={sorted((len(c) for c in self.clusters), reverse=True)}, "
                f"lanes={self.lane_efficiency:.0%}")

    @staticmethod
    def build(layer_idx: int, clusters: Sequence[Sequence[int]], H_q: int,
              H_kv: int) -> "LayerMerge":
        cl = validate_partition(clusters, H_kv, where=f"L{layer_idx}")
        return LayerMerge(layer_idx=int(layer_idx),
                          clusters=tuple(tuple(sorted(c)) for c in cl),
                          H_q=int(H_q), H_kv=int(H_kv))
