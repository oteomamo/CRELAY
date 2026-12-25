from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VALID_METHODS = ("elbow", "silhouette", "sim", "stability")

DEFAULT_SIM_TAUS = (0.70, 0.80, 0.90)

DEFAULT_SIM_PERCENTILES = (50.0, 75.0, 90.0)


def to_np32(x) -> np.ndarray:
    try:
        import torch as _torch
        if isinstance(x, _torch.Tensor):
            return x.detach().float().cpu().numpy()
    except Exception:
        pass
    arr = np.asarray(x)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    return arr


def q_rows_to_kv_rows(row: np.ndarray, H_kv: int) -> np.ndarray:
    H_q = int(row.shape[0])
    if H_kv >= H_q:
        return row
    groups, rem = divmod(H_q, H_kv)
    if rem:
        raise ValueError(
            f"[FeatureVote] H_q={H_q} is not a multiple of H_kv={H_kv}; cannot "
            f"map query-head features onto KV heads.")
    return row.reshape(H_kv, groups, -1).mean(axis=1).astype(np.float32, copy=False)


def kv_rows_concat(row: np.ndarray, H_kv: int) -> np.ndarray:
    H_q = int(row.shape[0])
    if H_kv >= H_q:
        return row
    groups, rem = divmod(H_q, H_kv)
    if rem:
        raise ValueError(
            f"[FeatureVote] H_q={H_q} is not a multiple of H_kv={H_kv}; cannot "
            f"map query-head features onto KV heads.")
    return row.reshape(H_kv, groups * row.shape[1]).astype(np.float32, copy=False)


def safe_standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std < 1e-4, 1.0, std)
    out = (X - mean) / std
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class NonFiniteFeatures(RuntimeError):
    pass


def build_feature_row(raw_row, H_kv: int, *, feat_row: str = "block",
                      attn_window: Optional[int] = 256,
                      pad_to_window: bool = False,
                      allow_nonfinite: bool = False,
                      kv_signature: str = "concat",
                      model_dtype=None, where: str = "") -> np.ndarray:
    row = to_np32(raw_row)

    if not np.isfinite(row).all():
        frac = float((~np.isfinite(row)).mean())
        msg = (f"[FeatureVote] {frac:.1%} of the attention features are "
               f"non-finite{(' at ' + where) if where else ''}. The calibration "
               f"forward pass overflowed -- softmax cannot produce NaN "
               f"otherwise. Model dtype is {model_dtype}; Gemma/Gemma-2/Gemma-3 "
               f"require bfloat16. Set CRELAY_ALLOW_NONFINITE_FEATURES=1 to "
               f"zero-fill and continue anyway (results will be meaningless).")
        if not allow_nonfinite:
            raise NonFiniteFeatures(msg)
        print("[WARNING] " + msg, flush=True)
        row = np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0)

    if feat_row == "final":
        n_cols = row.shape[1]
        s = int(round(n_cols ** 0.5))
        if s * s != n_cols:
            raise ValueError(
                f"[FeatureVote] feat_row='final' needs a square attention "
                f"block; got {n_cols} columns{(' at ' + where) if where else ''}")
        row = row[:, -s:]

    if kv_signature == "concat":
        joined = int(row.shape[0]) > int(H_kv)
        row = kv_rows_concat(row, H_kv)
        if joined and attn_window is not None and row.shape[1] > attn_window:
            raise ValueError(
                f"[FeatureVote] joined KV signature is {row.shape[1]} columns "
                f"wide{(' at ' + where) if where else ''}, over the "
                f"{attn_window}-column bound. Lower CRELAY_HM_FEAT_WINDOW, or "
                f"set CRELAY_HM_KV_SIGNATURE=mean.")
    else:
        row = q_rows_to_kv_rows(row, H_kv)

    if attn_window is not None:
        if row.shape[1] > attn_window:
            row = row[:, -attn_window:]
        elif pad_to_window and row.shape[1] < attn_window:
            pad = np.zeros((row.shape[0], attn_window - row.shape[1]),
                           dtype=np.float32)
            row = np.concatenate([pad, row], axis=1)
    return row


def pairwise_cosine(X: np.ndarray) -> np.ndarray:
    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)
    return np.clip(Xn @ Xn.T, -1.0, 1.0)


def offdiag(S: np.ndarray) -> np.ndarray:
    return S[~np.eye(S.shape[0], dtype=bool)]


def adaptive_sim_thresholds(X: np.ndarray,
                            percentiles: Sequence[float]) -> List[float]:
    off = offdiag(pairwise_cosine(X))
    if off.size == 0:
        return []
    return [float(np.percentile(off, q)) for q in percentiles]


def thresholds_saturated(X: np.ndarray, taus: Sequence[float],
                         min_distinct: int = 2) -> bool:
    off = offdiag(pairwise_cosine(X))
    if off.size == 0 or not taus:
        return False
    counts = {int((off >= t).sum()) for t in taus}
    if len(counts) < min_distinct:
        return True
    lo, hi = float(off.min()), float(off.max())
    return all(t <= lo for t in taus) or all(t >= hi for t in taus)


def resolve_sim_thresholds(X: np.ndarray, *, fixed: Sequence[float],
                           adaptive: bool,
                           percentiles: Sequence[float],
                           guard: bool = False) -> Tuple[List[float], str]:
    if adaptive:
        return adaptive_sim_thresholds(X, percentiles), "adaptive"
    if guard and thresholds_saturated(X, fixed):
        return adaptive_sim_thresholds(X, percentiles), "guarded->adaptive"
    return list(fixed), "fixed"


def _same_method(vote_name: str, method: str) -> bool:
    return vote_name == method or vote_name.startswith(method)


@dataclass
class Ballot:
    votes: Dict[str, List[int]] = field(default_factory=dict)
    errors: Dict[str, List[str]] = field(default_factory=dict)
    abstained: List[int] = field(default_factory=list)
    tau_log: List[dict] = field(default_factory=list)
    stability_curve: Dict[int, float] = field(default_factory=dict)
    n_prompts: int = 0

    def voted(self, method: str) -> bool:
        return any(_same_method(name, method)
                   for name, ks in self.votes.items() if ks)

    def silent_methods(self, methods: Sequence[str]) -> List[str]:
        return [m for m in methods if not self.voted(m)]

    def summary(self) -> str:
        parts = [f"{m}={ks}" for m, ks in sorted(self.votes.items()) if ks]
        tail = f" abstained={self.abstained}" if self.abstained else ""
        return ("; ".join(parts) or "no votes") + tail


def n_unique_rows(X: np.ndarray, atol: float = 1e-6) -> int:
    if X.shape[0] <= 1:
        return X.shape[0]
    return int(np.unique(np.round(X / atol).astype(np.int64), axis=0).shape[0])


@dataclass
class VotePolicy:
    methods: Tuple[str, ...] = VALID_METHODS
    standardize: bool = True
    sim_single_vote: bool = True
    sim_adaptive: bool = False
    sim_guard: bool = True
    sim_taus: Tuple[float, ...] = DEFAULT_SIM_TAUS
    sim_percentiles: Tuple[float, ...] = DEFAULT_SIM_PERCENTILES
    degenerate: str = "abstain"
    k_floor_mode: str = "off"
    metric: str = "euclidean"
    elbow_percentile: int = 85
    silhouette_threshold: float = 0.85
    allow_nonfinite: bool = False
    feat_row: str = "block"
    feat_window: int = 5
    feat_tail: bool = False
    feat_rope: bool = True
    kv_signature: str = "concat"
    balance_partitions: bool = False

    @staticmethod
    def from_env(**overrides) -> "VotePolicy":
        def _flag(name: str, default: str) -> bool:
            return os.environ.get(name, default).strip().lower() not in ("0", "off", "false", "no")

        pcts = tuple(float(x) for x in os.environ.get(
            "CRELAY_HM_SIM_PCT", "50,75,90").split(","))
        p = VotePolicy(
            sim_single_vote=_flag("CRELAY_HM_SIM_SINGLE_VOTE", "1"),
            sim_adaptive=_flag("CRELAY_HM_SIM_ADAPTIVE", "0"),
            sim_guard=_flag("CRELAY_HM_SIM_GUARD", "1"),
            sim_percentiles=pcts,
            degenerate=os.environ.get("CRELAY_HM_DEGENERATE_VOTE",
                                      "abstain").lower(),
            k_floor_mode=os.environ.get("CRELAY_HM_K_FLOOR", "off").lower(),
            metric=os.environ.get("CRELAY_HM_METRIC", "euclidean").lower(),
            allow_nonfinite=_flag("CRELAY_ALLOW_NONFINITE_FEATURES", "0"),
            feat_row=os.environ.get("CRELAY_HM_FEAT_ROW", "block").lower(),
            feat_window=int(os.environ.get("CRELAY_HM_FEAT_WINDOW", "5")),
            feat_tail=_flag("CRELAY_HM_FEAT_TAIL", "0"),
            feat_rope=_flag("CRELAY_HM_FEAT_ROPE", "1"),
            kv_signature=os.environ.get("CRELAY_HM_KV_SIGNATURE",
                                        "concat").lower(),
            balance_partitions=_flag("CRELAY_HM_BALANCE", "0"),
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(p, k, v)
        if p.kv_signature not in ("concat", "mean"):
            raise ValueError(f"[FeatureVote] kv_signature={p.kv_signature!r} "
                             f"must be 'concat' or 'mean'")
        if p.metric not in ("cosine", "euclidean"):
            raise ValueError(f"[FeatureVote] metric={p.metric!r} must be "
                             f"'cosine' or 'euclidean'")
        if p.feat_row not in ("block", "final"):
            raise ValueError(f"[FeatureVote] feat_row={p.feat_row!r} must be 'block' or 'final'")
        if p.degenerate not in ("abstain", "merge"):
            raise ValueError(f"[FeatureVote] degenerate={p.degenerate!r} must "
                             f"be 'abstain' or 'merge'")
        return p


def cast_ballot(rows: Sequence[np.ndarray], eff_max_k: int, H_kv: int,
                policy: VotePolicy) -> Ballot:
    from .online_heads import (cluster_elbow, cluster_silhouette,
                               cluster_similarity_threshold)

    b = Ballot(n_prompts=len(rows))
    votes: Dict[str, List[int]] = {}
    errors: Dict[str, List[str]] = {}

    mats = [safe_standardize(r) if policy.standardize
            else np.asarray(r, dtype=np.float32) for r in rows]

    voting = list(range(len(mats)))
    if policy.degenerate == "abstain":
        voting = []
        for p_idx, X in enumerate(mats):
            if n_unique_rows(X) <= 1:
                b.abstained.append(p_idx)
                errors.setdefault("degenerate", []).append(
                    f"p{p_idx}: all head rows identical; abstaining")
            else:
                voting.append(p_idx)

    taus: List[float] = []
    tau_src = "n/a"
    if "sim" in policy.methods and voting:
        pool = None
        if policy.sim_adaptive or policy.sim_guard:
            if len({mats[i].shape[1] for i in voting}) > 1:
                raise ValueError("adaptive SIM thresholds need features of equal length; use prompts of "
                                 "equal length, or set CRELAY_HM_SIM_ADAPTIVE=0 and CRELAY_HM_SIM_GUARD=0")
            pool = np.mean(np.stack([mats[i] for i in voting], axis=0), axis=0)
        taus, tau_src = resolve_sim_thresholds(
            pool, fixed=policy.sim_taus, adaptive=policy.sim_adaptive,
            percentiles=policy.sim_percentiles, guard=policy.sim_guard)
        b.tau_log.append({"taus": [round(t, 4) for t in taus],
                          "source": tau_src, "scope": "layer"})

    for p_idx in voting:
        X = mats[p_idx]
        Xe = X
        if policy.metric == "cosine":
            Xe = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)

        if "elbow" in policy.methods:
            try:
                votes.setdefault("elbow", []).append(
                    int(cluster_elbow(Xe, eff_max_k,
                                      percentile=policy.elbow_percentile)))
            except Exception as e:
                errors.setdefault("elbow", []).append(
                    f"p{p_idx}: {type(e).__name__}: {e}")

        if "silhouette" in policy.methods:
            try:
                votes.setdefault("silhouette", []).append(
                    int(cluster_silhouette(
                        Xe, eff_max_k, threshold=policy.silhouette_threshold,
                        metric="euclidean")))
            except Exception as e:
                errors.setdefault("silhouette", []).append(
                    f"p{p_idx}: {type(e).__name__}: {e}")

        if "sim" in policy.methods and taus:
            sim_ks: List[int] = []
            for slot, thr in enumerate(taus):
                try:
                    k, _ = cluster_similarity_threshold(X, thr)
                    sim_ks.append(int(max(1, min(k, H_kv))))
                except Exception as e:
                    errors.setdefault(f"sim@{thr:.2f}", []).append(
                        f"p{p_idx}: {type(e).__name__}: {e}")
                    sim_ks.append(None)
            live = [k for k in sim_ks if k is not None]
            if live:
                if policy.sim_single_vote:
                    votes.setdefault("sim", []).append(
                        sorted(live)[(len(live) - 1) // 2])
                else:
                    for slot, kk in enumerate(sim_ks):
                        if kk is not None:
                            votes.setdefault(f"sim{slot + 1}", []).append(kk)

    if "stability" in policy.methods and len(voting) >= 2:
        try:
            k_st, curve = stability_vote([mats[i] for i in voting], eff_max_k)
            if k_st is not None:
                votes["stability"] = [int(k_st)]
                b.stability_curve = {int(k): round(v, 4)
                                     for k, v in curve.items()}
        except Exception as e:
            errors.setdefault("stability", []).append(
                f"{type(e).__name__}: {e}")

    b.votes, b.errors = votes, errors
    return b


def labels_from_clusters(clusters: Sequence[Sequence[int]], H: int) -> np.ndarray:
    lab = np.zeros(H, dtype=np.int32)
    for c, members in enumerate(clusters):
        for h in members:
            lab[int(h)] = c
    return lab


def stability_vote(mats: Sequence[np.ndarray], max_k: int,
                   min_k: int = 2, tol: float = 0.9,
                   min_ari: float = 0.75
                   ) -> Tuple[Optional[int], Dict[int, float]]:
    from sklearn.metrics import adjusted_rand_score

    from .online_heads import compute_clusters

    if len(mats) < 2:
        return None, {}
    H = int(mats[0].shape[0])
    hi = min(int(max_k), H - 1)
    if hi < min_k:
        return None, {}

    scores: Dict[int, float] = {}
    for K in range(min_k, hi + 1):
        labs = []
        for X in mats:
            try:
                labs.append(labels_from_clusters(
                    compute_clusters(X, K, strict=False), H))
            except Exception:
                pass
        if len(labs) < 2:
            continue
        pair = [adjusted_rand_score(labs[i], labs[j])
                for i in range(len(labs)) for j in range(i + 1, len(labs))]
        if pair:
            scores[K] = float(np.mean(pair))
    if not scores:
        return None, {}

    ceiling = max(scores.values())
    floor = max(min_ari, ceiling * tol)
    ks = sorted(scores)
    run: List[int] = []
    for k in ks:
        if scores[k] >= floor:
            run.append(k)
        elif run:
            break
    if not run:
        return None, scores
    return int(run[-1]), scores


def within_cluster_distortion(X: np.ndarray,
                              clusters: Sequence[Sequence[int]]) -> float:
    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)
    tot, n = 0.0, 0
    for c in clusters:
        if not len(c):
            continue
        idx = list(c)
        cen = Xn[idx].mean(axis=0)
        cen = cen / max(float(np.linalg.norm(cen)), 1e-9)
        tot += float(np.sum(1.0 - Xn[idx] @ cen))
        n += len(idx)
    return tot / max(1, n)


def balanced_partition(X: np.ndarray, K: int,
                       init: Optional[Sequence[Sequence[int]]] = None
                       ) -> List[List[int]]:
    H = int(X.shape[0])
    K = max(1, min(int(K), H))
    if K == 1:
        return [list(range(H))]
    if K >= H:
        return [[i] for i in range(H)]

    Xn = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-9, None)

    if init is None:
        init = [list(range(i, H, K)) for i in range(K)]
    cents = []
    for c in init:
        if not len(c):
            continue
        m = Xn[list(c)].mean(axis=0)
        cents.append(m / max(float(np.linalg.norm(m)), 1e-9))
    while len(cents) < K:
        cents.append(Xn[len(cents) % H])
    C = np.stack(cents[:K], axis=0)

    base, rem = divmod(H, K)
    quota = [base + (1 if i < rem else 0) for i in range(K)]

    cost = 1.0 - Xn @ C.T
    order = sorted(((float(cost[h, c]), h, c)
                    for h in range(H) for c in range(K)))
    out: List[List[int]] = [[] for _ in range(K)]
    placed = set()
    for _, h, c in order:
        if h in placed or len(out[c]) >= quota[c]:
            continue
        out[c].append(h)
        placed.add(h)
        if len(placed) == H:
            break
    return [sorted(c) for c in out if c]


def choose_partition(X: np.ndarray, K: int, base: Sequence[Sequence[int]],
                     *, tol: float = 0.05,
                     min_efficiency: float = 0.75) -> Tuple[List[List[int]], str]:
    from .merge_core import lane_efficiency

    base = [list(c) for c in base if len(c)]
    eff = lane_efficiency([len(c) for c in base])
    if eff >= min_efficiency or len(base) <= 1:
        return base, f"as-clustered (lanes {eff:.0%})"

    alt = balanced_partition(X, len(base), init=base)
    if len(alt) != len(base):
        return base, f"as-clustered (balanced variant changed K, rejected)"

    d0 = within_cluster_distortion(X, base)
    d1 = within_cluster_distortion(X, alt)
    eff1 = lane_efficiency([len(c) for c in alt])
    if eff1 > eff and d1 <= d0 * (1.0 + tol) + 1e-12:
        return alt, (f"rebalanced (lanes {eff:.0%}->{eff1:.0%}, "
                     f"distortion {d0:.4f}->{d1:.4f})")
    return base, (f"as-clustered (lanes {eff:.0%}; balanced variant cost "
                  f"{d1:.4f} vs {d0:.4f})")


def lower_median(vals: Sequence[int]) -> int:
    s = sorted(vals)
    return int(s[(len(s) - 1) // 2])


def hierarchical_median(ballot: Ballot, H_kv: int) -> Tuple[int, Dict[str, int]]:
    per_method = {m: lower_median(ks) for m, ks in ballot.votes.items() if ks}
    if not per_method:
        return int(H_kv), {}
    return lower_median(list(per_method.values())), per_method


def data_floor(ballot: Ballot) -> int:
    conservative: List[int] = []
    for name, ks in ballot.votes.items():
        if _same_method(name, "sim"):
            continue
        conservative.extend(ks)
    if not conservative:
        return 1
    s = sorted(conservative)
    return int(s[len(s) // 2])


def apply_k_floor(k_selected: int, ballot: Ballot, H_kv: int,
                  policy: VotePolicy) -> Tuple[int, int]:
    floor = 1
    if policy.k_floor_mode not in ("off", "0", "none", "false", "no"):
        floor = data_floor(ballot)
    floor = min(max(1, floor), H_kv)
    return max(floor, min(k_selected, H_kv)), floor
