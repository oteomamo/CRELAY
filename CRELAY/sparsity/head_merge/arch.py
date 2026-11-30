from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .utils import get_config_value

FULL = "full"
SLIDING = "sliding"
CHUNKED = "chunked"
LATENT = "latent"
OTHER = "other"

MERGEABLE_KINDS = (FULL, SLIDING, CHUNKED)

_LAYER_TYPE_PATTERNS: Sequence[Tuple[str, str]] = (
    ("sliding", SLIDING),
    ("chunked", CHUNKED),
    ("local", SLIDING),
    ("full", FULL),
    ("global", FULL),
    ("latent", LATENT),
    ("mamba", OTHER),
    ("linear", OTHER),
    ("recurrent", OTHER),
    ("conv", OTHER),
)


def _classify_layer_type(token: Any) -> str:
    s = str(token or "").strip().lower()
    for needle, kind in _LAYER_TYPE_PATTERNS:
        if needle in s:
            return kind
    return OTHER


@dataclass(frozen=True)
class LayerSpec:
    index: int
    kind: str
    window: Optional[int]
    H_q: int
    H_kv: int
    head_dim: int
    source: str

    @property
    def is_full(self) -> bool:
        return self.kind == FULL

    @property
    def is_sliding(self) -> bool:
        return self.kind in (SLIDING, CHUNKED)

    @property
    def mergeable(self) -> bool:
        return self.kind in MERGEABLE_KINDS and self.H_kv >= 2

    def kv_bytes_per_seq(self, context_len: int, dtype_bytes: int = 2,
                         K: Optional[int] = None) -> int:
        heads = self.H_kv if K is None else int(K)
        tokens = context_len
        if self.is_sliding and self.window:
            tokens = min(context_len, int(self.window))
        return 2 * heads * self.head_dim * tokens * dtype_bytes


@dataclass(frozen=True)
class ModelSpec:
    model_id: Optional[str]
    model_type: str
    n_layers: int
    H_q: int
    H_kv: int
    head_dim: int
    layers: Tuple[LayerSpec, ...]
    warnings: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_gqa(self) -> bool:
        return self.H_kv < self.H_q

    @property
    def full_layers(self) -> List[int]:
        return [l.index for l in self.layers if l.is_full]

    @property
    def sliding_layers(self) -> List[int]:
        return [l.index for l in self.layers if l.is_sliding]

    @property
    def unmergeable_layers(self) -> List[int]:
        return [l.index for l in self.layers if not l.mergeable]

    @property
    def is_mixed(self) -> bool:
        return len({l.kind for l in self.layers}) > 1

    @property
    def kinds(self) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        for l in self.layers:
            out.setdefault(l.kind, []).append(l.index)
        return out

    def layer(self, index: int) -> LayerSpec:
        return self.layers[index]

    def pattern_string(self) -> str:
        code = {FULL: "F", SLIDING: "S", CHUNKED: "C", LATENT: "L"}
        return "".join(code.get(l.kind, ".") for l in self.layers)

    def describe(self) -> str:
        lines = [
            f"[Arch] {self.model_id or self.model_type}: type={self.model_type} "
            f"L={self.n_layers} H_q={self.H_q} H_kv={self.H_kv} "
            f"head_dim={self.head_dim} ({'GQA' if self.is_gqa else 'MHA'})",
        ]
        if self.is_mixed:
            kinds = ", ".join(f"{k}={len(v)}" for k, v in sorted(self.kinds.items()))
            lines.append(f"[Arch] MIXED attention ({kinds}); pattern "
                         f"{self.pattern_string()}")
            wins = sorted({l.window for l in self.layers if l.is_sliding and l.window})
            if wins:
                lines.append(f"[Arch] sliding window(s): {wins} tokens; "
                             f"full-attention layers: {self.full_layers}")
            shares = " ".join(f"{r['context_len'] // 1024}k:{r['full_share']:.0%}"
                              for r in self.byte_share_table())
            lines.append(f"[Arch] share of KV bytes held by the "
                         f"{len(self.full_layers)} full layers -- {shares}. "
                         f"Fencing them off caps the achievable byte saving.")
        else:
            lines.append(f"[Arch] uniform attention: {self.layers[0].kind} "
                         f"(source: {self.layers[0].source})")
        if self.unmergeable_layers:
            lines.append(f"[Arch] not mergeable: {self.unmergeable_layers}")
        for w in self.warnings:
            lines.append(f"[Arch][WARN] {w}")
        return "\n".join(lines)

    def kv_bytes_per_seq(self, context_len: int, dtype_bytes: int = 2,
                         per_layer_k: Optional[Sequence[int]] = None) -> int:
        total = 0
        for l in self.layers:
            if l.kind not in MERGEABLE_KINDS:
                continue
            K = None if per_layer_k is None else per_layer_k[l.index]
            total += l.kv_bytes_per_seq(context_len, dtype_bytes, K)
        return total

    def capacity_report(self, per_layer_k: Sequence[int], context_len: int,
                        dtype_bytes: int = 2) -> Dict[str, Any]:
        base_heads = sum(l.H_kv for l in self.layers if l.mergeable)
        kept_heads = sum(per_layer_k[l.index] for l in self.layers if l.mergeable)
        before = self.kv_bytes_per_seq(context_len, dtype_bytes)
        after = self.kv_bytes_per_seq(context_len, dtype_bytes, per_layer_k)
        merged = [l.index for l in self.layers
                  if l.mergeable and per_layer_k[l.index] < l.H_kv]
        full_bytes = sum(l.kv_bytes_per_seq(context_len, dtype_bytes)
                         for l in self.layers if l.is_full)
        return {
            "context_len": context_len,
            "head_reduction": 0.0 if not base_heads
            else 1.0 - kept_heads / base_heads,
            "byte_reduction": 0.0 if not before else 1.0 - after / before,
            "bytes_before": before,
            "bytes_after": after,
            "heads_before": base_heads,
            "heads_after": kept_heads,
            "full_byte_share": 0.0 if not before else full_bytes / before,
            "merged_layers": merged,
            "merged_full_layers": [i for i in merged if self.layers[i].is_full],
            "merged_sliding_layers": [i for i in merged
                                      if self.layers[i].is_sliding],
        }

    def byte_share_table(self, contexts: Sequence[int] = (2048, 8192, 32768,
                                                          131072),
                         dtype_bytes: int = 2) -> List[Dict[str, Any]]:
        rows = []
        for ctx in contexts:
            total = self.kv_bytes_per_seq(ctx, dtype_bytes)
            full = sum(l.kv_bytes_per_seq(ctx, dtype_bytes)
                       for l in self.layers if l.is_full)
            rows.append({"context_len": ctx, "bytes": total,
                         "full_share": 0.0 if not total else full / total})
        return rows


def _int_or_none(v) -> Optional[int]:
    try:
        if v is None or isinstance(v, bool):
            return None
        i = int(v)
        return i if i > 0 else None
    except (TypeError, ValueError):
        return None


def _resolve_kinds(cfg, n_layers: int) -> Tuple[List[str], List[Optional[int]], str]:
    window = _int_or_none(get_config_value(cfg, "sliding_window", None))
    use_sw = get_config_value(cfg, "use_sliding_window", None)
    if use_sw is False:
        window = None

    layer_types = get_config_value(cfg, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and len(layer_types) == n_layers:
        kinds = [_classify_layer_type(t) for t in layer_types]
        wins = [window if k in (SLIDING, CHUNKED) else None for k in kinds]
        return kinds, wins, "config.layer_types"

    if window is None:
        return [FULL] * n_layers, [None] * n_layers, "no sliding_window in config"

    pattern = _int_or_none(get_config_value(cfg, "sliding_window_pattern", None))
    if pattern and pattern > 1:
        kinds = [FULL if (i + 1) % pattern == 0 else SLIDING
                 for i in range(n_layers)]
        wins = [None if k == FULL else window for k in kinds]
        return kinds, wins, f"sliding_window_pattern={pattern}"

    max_window_layers = _int_or_none(
        get_config_value(cfg, "max_window_layers", None))
    if max_window_layers is not None and max_window_layers < n_layers:
        kinds = [FULL if i < max_window_layers else SLIDING
                 for i in range(n_layers)]
        wins = [None if k == FULL else window for k in kinds]
        return kinds, wins, f"max_window_layers={max_window_layers}"

    return ([SLIDING] * n_layers, [window] * n_layers,
            f"sliding_window={window}, no pattern -> every layer sliding")


def resolve_model_spec(model_or_config_or_id, model_id: Optional[str] = None) -> ModelSpec:
    cfg = model_or_config_or_id
    if isinstance(cfg, str):
        from transformers import AutoConfig
        model_id = model_id or cfg
        cfg = AutoConfig.from_pretrained(cfg, trust_remote_code=True)
    elif hasattr(cfg, "config"):
        cfg = cfg.config

    warnings: List[str] = []

    n_layers = _int_or_none(get_config_value(cfg, "num_hidden_layers", None))
    H_q = _int_or_none(get_config_value(cfg, "num_attention_heads", None))
    if n_layers is None or H_q is None:
        raise ValueError(
            f"[Arch] cannot resolve num_hidden_layers/num_attention_heads from "
            f"{type(cfg).__name__}; got L={n_layers} H_q={H_q}")

    _glm_kv = H_q
    if get_config_value(cfg, "multi_query_attention", False):
        _glm_kv = get_config_value(cfg, "multi_query_group_num", H_q)

    H_kv = _int_or_none(
        get_config_value(cfg, "num_key_value_heads",
                         get_config_value(cfg, "num_kv_heads",
                                          get_config_value(cfg, "n_kv_heads",
                                                           _glm_kv)))) or H_q

    head_dim = _int_or_none(get_config_value(cfg, "head_dim", None))
    if head_dim is None:
        hidden = _int_or_none(get_config_value(cfg, "hidden_size", None))
        head_dim = (hidden // H_q) if hidden else 0
        if not head_dim:
            warnings.append("head_dim unknown; byte accounting disabled")

    kinds, windows, source = _resolve_kinds(cfg, n_layers)

    if _int_or_none(get_config_value(cfg, "kv_lora_rank", None)):
        kinds = [LATENT] * n_layers
        source = "kv_lora_rank -> multi-head latent attention"
        warnings.append(
            "multi-head latent attention (kv_lora_rank set): KV heads are not "
            "materialised per head, so head-merge does not apply")

    if H_kv < 2:
        warnings.append(
            f"H_kv={H_kv}: a single KV head cannot be merged with anything")

    layers = tuple(
        LayerSpec(index=i, kind=kinds[i], window=windows[i], H_q=H_q,
                  H_kv=H_kv, head_dim=head_dim, source=source)
        for i in range(n_layers)
    )

    if len({l.kind for l in layers}) > 1:
        warnings.append(
            "mixed attention kinds: a reduction in KV heads is NOT a "
            "proportional reduction in KV bytes; use capacity_report()")

    return ModelSpec(
        model_id=model_id,
        model_type=str(get_config_value(cfg, "model_type", "") or "unknown"),
        n_layers=n_layers, H_q=H_q, H_kv=H_kv, head_dim=head_dim,
        layers=layers, warnings=tuple(warnings),
    )


def format_layers_spec(indices: Sequence[int]) -> str:
    idx = sorted(set(int(i) for i in indices))
    if not idx:
        return ""
    out, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i == prev + 1:
            prev = i
            continue
        out.append((start, prev))
        start = prev = i
    out.append((start, prev))
    return "".join(f"[{a}]" if a == b else f"[{a},{b}]" for a, b in out)


def slug_for(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", model_id.split("/")[-1]).strip("_")
