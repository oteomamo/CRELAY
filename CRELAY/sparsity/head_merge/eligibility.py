from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set

from .arch import MERGEABLE_KINDS, ModelSpec, format_layers_spec

DEFAULT_SHALLOW_FRAC = 0.60

ATTENTION_POLICIES = ("merge", "protect", "only")


@dataclass
class FencePolicy:
    shallow_frac: float = DEFAULT_SHALLOW_FRAC
    protect_layers: Sequence[int] = ()
    protect_last: int = 0
    attention_policy: str = "merge"
    sliding_equiv_frac: Optional[float] = None
    context_len: int = 4096

    @staticmethod
    def from_env(**overrides) -> "FencePolicy":
        def _f(name, cast, default):
            raw = os.environ.get(name)
            if raw is None or raw == "":
                return default
            try:
                return cast(raw)
            except (TypeError, ValueError):
                raise ValueError(
                    f"[Fence] {name}={raw!r} is not a valid "
                    f"{cast.__name__}") from None

        p = FencePolicy(
            shallow_frac=_f("CRELAY_HM_FENCE_SHALLOW", float,
                            DEFAULT_SHALLOW_FRAC),
            protect_last=_f("CRELAY_HM_FENCE_PROTECT_LAST", int, 0),
            attention_policy=os.environ.get("CRELAY_HM_FENCE_ATTENTION",
                                            "merge").strip().lower(),
        )
        raw = os.environ.get("CRELAY_HM_PROTECT_LAYERS", "").strip()
        if raw:
            p.protect_layers = parse_layer_list(raw)
        for k, v in overrides.items():
            if v is not None:
                setattr(p, k, v)
        if p.attention_policy not in ATTENTION_POLICIES:
            raise ValueError(
                f"[Fence] attention_policy={p.attention_policy!r} is not one of "
                f"{ATTENTION_POLICIES}")
        if not 0.0 <= p.shallow_frac < 1.0:
            raise ValueError(
                f"[Fence] shallow_frac must be in [0, 1), got {p.shallow_frac}")
        return p


def parse_layer_list(raw: str) -> List[int]:
    out: Set[int] = set()
    for chunk in str(raw).replace(" ", "").split(","):
        if not chunk:
            continue
        if "-" in chunk[1:]:
            a, b = chunk.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(chunk))
    return sorted(out)


@dataclass(frozen=True)
class LayerVerdict:
    index: int
    eligible: bool
    rule: str
    reason: str


@dataclass
class FenceReport:
    policy: FencePolicy
    verdicts: Dict[int, LayerVerdict]
    spec: ModelSpec = field(repr=False, default=None)

    @property
    def eligible(self) -> List[int]:
        return [i for i, v in sorted(self.verdicts.items()) if v.eligible]

    @property
    def blocked(self) -> List[int]:
        return [i for i, v in sorted(self.verdicts.items()) if not v.eligible]

    def by_rule(self) -> Dict[str, List[int]]:
        out: Dict[str, List[int]] = {}
        for i, v in sorted(self.verdicts.items()):
            if not v.eligible:
                out.setdefault(v.rule, []).append(i)
        return out

    def layers_spec(self) -> str:
        return format_layers_spec(self.eligible)

    def describe(self) -> str:
        p = self.policy
        lines = [
            f"[Fence] policy: shallow_frac={p.shallow_frac} "
            f"attention={p.attention_policy} protect_last={p.protect_last} "
            f"protect_layers={list(p.protect_layers) or '-'}",
            f"[Fence] eligible {len(self.eligible)}/{len(self.verdicts)} "
            f"layers -> {self.layers_spec() or '(none)'}",
        ]
        for rule, idx in sorted(self.by_rule().items()):
            sample = self.verdicts[idx[0]].reason
            lines.append(f"[Fence]   blocked by {rule}: "
                         f"{format_layers_spec(idx)}  ({sample})")
        if not self.eligible:
            lines.append("[Fence][WARN] no layer is eligible; the plan will be "
                         "a no-op")
        return "\n".join(lines)


def evaluate_fence(spec: ModelSpec, policy: Optional[FencePolicy] = None,
                   restrict_to: Optional[Iterable[int]] = None) -> FenceReport:
    policy = policy or FencePolicy()
    n = spec.n_layers
    shallow_cut = int(math.ceil(policy.shallow_frac * n))
    protect = set(int(i) for i in policy.protect_layers)
    last_cut = n - policy.protect_last if policy.protect_last > 0 else n
    requested = None if restrict_to is None else set(int(i) for i in restrict_to)

    verdicts: Dict[int, LayerVerdict] = {}
    for layer in spec.layers:
        i = layer.index

        if layer.kind not in MERGEABLE_KINDS:
            verdicts[i] = LayerVerdict(
                i, False, "structural",
                f"attention kind {layer.kind!r} has no per-head KV cache")
            continue
        if layer.H_kv < 2:
            verdicts[i] = LayerVerdict(
                i, False, "structural",
                f"H_kv={layer.H_kv}: nothing to merge with")
            continue

        if i in protect:
            verdicts[i] = LayerVerdict(
                i, False, "protected",
                "listed in protect_layers")
            continue

        if i < shallow_cut:
            verdicts[i] = LayerVerdict(
                i, False, "depth",
                f"layer {i} < shallow cut {shallow_cut} "
                f"({policy.shallow_frac:.0%} of {n})")
            continue
        if i >= last_cut:
            verdicts[i] = LayerVerdict(
                i, False, "depth",
                f"within the protected last {policy.protect_last} layers")
            continue

        if spec.is_mixed:
            if policy.attention_policy == "protect" and layer.is_full:
                verdicts[i] = LayerVerdict(
                    i, False, "attention",
                    "full-attention layer, attention_policy=protect")
                continue
            if policy.attention_policy == "only" and not layer.is_full:
                verdicts[i] = LayerVerdict(
                    i, False, "attention",
                    "sliding layer, attention_policy=only")
                continue
            if (policy.sliding_equiv_frac is not None and layer.is_sliding
                    and layer.window
                    and layer.window >= policy.sliding_equiv_frac * policy.context_len):
                verdicts[i] = LayerVerdict(
                    i, False, "attention",
                    f"window {layer.window} >= "
                    f"{policy.sliding_equiv_frac:.0%} of context "
                    f"{policy.context_len}: effectively full attention")
                continue

        if requested is not None and i not in requested:
            verdicts[i] = LayerVerdict(
                i, False, "requested",
                "outside the caller's --hm-dynamic-layers window")
            continue

        verdicts[i] = LayerVerdict(i, True, "eligible", "no rule blocks it")

    return FenceReport(policy=policy, verdicts=verdicts, spec=spec)


def allocate_uniform(spec: ModelSpec, eligible: Sequence[int],
                     target_frac: float, k_floor: int = 1) -> List[int]:
    per_layer_k = [l.H_kv for l in spec.layers]
    if not eligible or target_frac <= 0:
        return per_layer_k

    H_kv = spec.H_kv
    total_heads = sum(l.H_kv for l in spec.layers if l.mergeable)
    want = int(round(target_frac * total_heads))
    room = sum(max(0, H_kv - k_floor) for _ in eligible)
    if want > room:
        want = room

    removed = 0
    order = sorted(eligible, reverse=True)
    while removed < want:
        progressed = False
        for i in order:
            if removed >= want:
                break
            if per_layer_k[i] > k_floor:
                per_layer_k[i] -= 1
                removed += 1
                progressed = True
        if not progressed:
            break
    return per_layer_k


def allocate_proportional(spec: ModelSpec, eligible: Sequence[int],
                          proposal_k: Sequence[int], target_frac: float,
                          k_floor: int = 1) -> List[int]:
    per_layer_k = [l.H_kv for l in spec.layers]
    H_kv = spec.H_kv
    total_heads = sum(l.H_kv for l in spec.layers if l.mergeable)
    if not eligible or target_frac <= 0 or not total_heads:
        return per_layer_k

    want = int(round(target_frac * total_heads))
    elig = sorted(eligible)
    wish = {i: max(0, H_kv - int(proposal_k[i])) for i in elig}
    room = {i: max(0, H_kv - k_floor) for i in elig}
    want = min(want, sum(room.values()))
    total_wish = sum(wish.values())

    if total_wish <= 0:
        return allocate_uniform(spec, elig, target_frac, k_floor)

    scale = want / total_wish
    exact = {i: wish[i] * scale for i in elig}
    take = {i: min(room[i], int(exact[i])) for i in elig}
    left = want - sum(take.values())

    order = sorted(elig, key=lambda i: (-(exact[i] - int(exact[i])), -i))
    while left > 0:
        progressed = False
        for i in order:
            if left <= 0:
                break
            if take[i] < room[i]:
                take[i] += 1
                left -= 1
                progressed = True
        if not progressed:
            break

    for i in elig:
        per_layer_k[i] = H_kv - take[i]
    return per_layer_k


def summarize_plan(spec: ModelSpec, per_layer_k: Sequence[int],
                   context_len: int = 4096) -> str:
    r = spec.capacity_report(per_layer_k, context_len)
    lines = [
        f"[Plan] KV heads {r['heads_before']} -> {r['heads_after']} "
        f"({r['head_reduction']:.1%} fewer heads) over "
        f"{len(r['merged_layers'])} merged layers",
        f"[Plan] merged layers: {format_layers_spec(r['merged_layers']) or '(none)'}",
    ]
    if spec.is_mixed:
        lines.append(
            f"[Plan] at {context_len} tokens that is {r['byte_reduction']:.1%} "
            f"of the KV BYTES (full layers hold {r['full_byte_share']:.0%} of "
            f"them; {len(r['merged_full_layers'])} of "
            f"{len(spec.full_layers)} full layers merged)")
    return "\n".join(lines)
