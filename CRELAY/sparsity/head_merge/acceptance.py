from __future__ import annotations

import os
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from .arch import ModelSpec


@dataclass
class AcceptanceThresholds:
    max_kl: float = 0.05
    min_top1_agree: float = 0.95
    max_rel_nll: float = 0.02

    @staticmethod
    def from_env(**overrides) -> "AcceptanceThresholds":
        def _f(name, default):
            raw = os.environ.get(name)
            try:
                return float(raw) if raw not in (None, "") else default
            except ValueError:
                raise ValueError(
                    f"[Acceptance] {name}={raw!r} is not a number") from None

        t = AcceptanceThresholds(
            max_kl=_f("CRELAY_HM_ACCEPT_KL", 0.05),
            min_top1_agree=_f("CRELAY_HM_ACCEPT_TOP1", 0.95),
            max_rel_nll=_f("CRELAY_HM_ACCEPT_NLL", 0.02),
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(t, k, v)
        return t

    def check(self, m: "AcceptanceMetrics") -> List[str]:
        out = []
        if m.kl > self.max_kl:
            out.append(f"KL {m.kl:.4f} > {self.max_kl:.4f} nats")
        if m.top1_agree < self.min_top1_agree:
            out.append(f"top-1 agreement {m.top1_agree:.3f} < "
                       f"{self.min_top1_agree:.3f}")
        if m.rel_nll > self.max_rel_nll:
            out.append(f"relative NLL increase {m.rel_nll:+.4f} > "
                       f"{self.max_rel_nll:.4f}")
        return out


@dataclass
class AcceptanceMetrics:
    kl: float = 0.0
    top1_agree: float = 1.0
    rel_nll: float = 0.0
    nll_base: float = 0.0
    nll_merged: float = 0.0
    kl_p95: float = 0.0
    n_prompts: int = 0
    n_positions: int = 0
    seconds: float = 0.0

    def summary(self) -> str:
        return (f"KL={self.kl:.4f} (p95 {self.kl_p95:.4f})  "
                f"top1={self.top1_agree:.3f}  "
                f"relNLL={self.rel_nll:+.4f}  "
                f"[{self.n_prompts} prompts, {self.n_positions} positions, "
                f"{self.seconds:.1f}s]")


@dataclass
class AcceptanceResult:
    passed: bool
    metrics: AcceptanceMetrics
    failures: List[str] = field(default_factory=list)
    target: Optional[float] = None
    achieved: Optional[float] = None
    blame: Dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"passed": self.passed, "failures": list(self.failures),
                "target": self.target, "achieved": self.achieved,
                "metrics": asdict(self.metrics),
                "blame": {str(k): v for k, v in self.blame.items()}}


class MergeSimulator:
    def __init__(self, model, clusters_by_layer: Dict[int, List[List[int]]]):
        self.model = model
        self.clusters_by_layer = {int(k): v for k, v in clusters_by_layer.items()
                                  if v}
        self._patched: List[Tuple[Any, Any, str]] = []
        self._mod2layer: Dict[int, int] = {}
        self._mix_cache: Dict[Tuple[int, torch.dtype, torch.device], torch.Tensor] = {}
        self.active: Dict[int, bool] = {li: True for li in self.clusters_by_layer}
        self.hits: Dict[int, int] = {li: 0 for li in self.clusters_by_layer}

    def _attention_modules(self) -> Dict[int, Any]:
        from .utils import get_transformer_layers

        layers = get_transformer_layers(self.model)
        if layers is None:
            raise RuntimeError(
                "[Acceptance] could not locate the decoder layer list on "
                f"{type(self.model).__name__}; add its path to "
                "utils.get_transformer_layers")
        out = {}
        for li in self.clusters_by_layer:
            if li >= len(layers):
                raise RuntimeError(
                    f"[Acceptance] plan names layer {li} but the model has "
                    f"{len(layers)} layers")
            blk = layers[li]
            attn = (getattr(blk, "self_attn", None)
                    or getattr(blk, "self_attention", None)
                    or getattr(blk, "attn", None))
            if attn is None:
                raise RuntimeError(
                    f"[Acceptance] layer {li}: no attention submodule found")
            out[li] = attn
        return out

    def _mixing_matrix(self, li: int, dtype, device) -> torch.Tensor:
        key = (li, dtype, device)
        cached = self._mix_cache.get(key)
        if cached is not None:
            return cached
        clusters = self.clusters_by_layer[li]
        H = sum(len(c) for c in clusters)
        M = torch.zeros((H, H), dtype=dtype, device=device)
        for members in clusters:
            if not members:
                continue
            w = 1.0 / float(len(members))
            idx = torch.tensor([int(h) for h in members], device=device)
            M[idx.unsqueeze(1), idx.unsqueeze(0)] = w
        self._mix_cache[key] = M
        return M

    def _merge_kv(self, li: int, key: torch.Tensor, value: torch.Tensor):
        H = key.shape[1]
        clusters = self.clusters_by_layer[li]
        flat = sorted(int(h) for c in clusters for h in c)
        if flat != list(range(H)):
            raise RuntimeError(
                f"[Acceptance] L{li}: clusters are not a partition of "
                f"range({H}); got {flat}")
        if all(len(c) == 1 for c in clusters):
            return key, value
        M = self._mixing_matrix(li, key.dtype, key.device)
        return (torch.einsum("ij,bjsd->bisd", M, key),
                torch.einsum("ij,bjsd->bisd", M, value))

    @contextmanager
    def applied(self):
        mods = self._attention_modules()
        self._mod2layer = {id(m): li for li, m in mods.items()}

        impl = getattr(getattr(self.model, "config", None),
                       "_attn_implementation", None) or "eager"

        if impl == "sdpa":
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            orig = ALL_ATTENTION_FUNCTIONS.get("sdpa")
            if orig is None:
                raise RuntimeError(
                    "[Acceptance] attn_implementation='sdpa' but no 'sdpa' "
                    "entry in ALL_ATTENTION_FUNCTIONS to hook.")
            self._install(orig,
                          lambda fn: ALL_ATTENTION_FUNCTIONS.__setitem__("sdpa", fn),
                          "ALL_ATTENTION_FUNCTIONS['sdpa']")
        elif impl == "eager":
            module_names = {type(m).__module__ for m in mods.values()}
            n_before = len(self._patched)
            for name in sorted(module_names):
                tmod = sys.modules.get(name)
                orig = getattr(tmod, "eager_attention_forward", None)
                if orig is None:
                    continue
                self._install(
                    orig,
                    lambda fn, _t=tmod: setattr(_t, "eager_attention_forward", fn),
                    f"{name}.eager_attention_forward")
            if len(self._patched) == n_before:
                raise RuntimeError(
                    "[Acceptance] no eager_attention_forward found on "
                    f"{sorted(module_names)}; this architecture cannot be "
                    "simulated and the plan must not be shipped unverified.")
        else:
            raise RuntimeError(
                f"[Acceptance] attn_implementation={impl!r} has no hook site "
                f"here, so the merge would silently NOT be applied and the "
                f"measurement would describe an unmerged model. Load the "
                f"calibration model with 'eager' or 'sdpa'.")
        try:
            yield self
        finally:
            for restore, fn, _label in reversed(self._patched):
                restore(fn)
            self._patched = []

    def _install(self, orig, setter, label):
        if getattr(orig, "_crelay_merge_wrapper", False):
            raise RuntimeError(
                f"[Acceptance] {label} already holds a CRELAY merge wrapper. A "
                f"previous `applied()` block did not restore it, so this "
                f"measurement would stack two merges and report the difference "
                f"between them instead of against the unmerged model.")
        wrapper = self._make_wrapper(orig)
        wrapper._crelay_merge_wrapper = True
        setter(wrapper)
        self._patched.append((setter, orig, label))

    def _make_wrapper(self, orig_fn):
        def wrapper(module, query, key, value, *a, **kw):
            li = self._mod2layer.get(id(module))
            if li is not None and self.active.get(li, False):
                key, value = self._merge_kv(li, key, value)
                self.hits[li] = self.hits.get(li, 0) + 1
            return orig_fn(module, query, key, value, *a, **kw)
        return wrapper

    def only(self, layers: Optional[Iterable[int]]):
        if layers is None:
            self.active = {li: True for li in self.clusters_by_layer}
        else:
            want = set(int(x) for x in layers)
            self.active = {li: (li in want) for li in self.clusters_by_layer}

    def assert_applied(self):
        missed = [li for li, on in self.active.items()
                  if on and not self.hits.get(li)]
        if missed:
            raise RuntimeError(
                f"[Acceptance] layers {missed} were in the plan but their "
                f"attention was never intercepted; the measurement would "
                f"describe an unmerged model.")


DEFAULT_MAX_SCORED_POSITIONS = 512


def _sampled_positions(S: int, cap: int, device) -> torch.Tensor:
    lo = 1
    n = max(1, min(int(cap), S - lo))
    return torch.linspace(lo, S - 1, n, device=device).long().unique()


def _forward_sampled_logprobs(model, enc, pos: torch.Tensor):
    with torch.inference_mode():
        out = model(**enc, use_cache=False)
        sel = out.logits[:, pos, :].float()
        del out
    return torch.log_softmax(sel, dim=-1)


def _pair_metrics(lp_b: torch.Tensor, lp_m: torch.Tensor,
                  targets: torch.Tensor):
    kl = (lp_b.exp() * (lp_b - lp_m)).sum(dim=-1)
    agree = (lp_b.argmax(-1) == lp_m.argmax(-1)).float()
    nll_b = -lp_b.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    nll_m = -lp_m.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return kl.flatten(), agree.flatten(), nll_b.flatten(), nll_m.flatten()


def measure_plan(model, tokenizer, prompts: Sequence[str],
                 clusters_by_layer: Dict[int, List[List[int]]],
                 device: str = "cuda", max_length: int = 512,
                 restrict_layers: Optional[Iterable[int]] = None,
                 max_scored_positions: int = DEFAULT_MAX_SCORED_POSITIONS,
                 verbose: bool = True) -> AcceptanceMetrics:
    t0 = time.perf_counter()
    sim = MergeSimulator(model, clusters_by_layer)
    sim.only(restrict_layers)

    kls, agrees, nll_b, nll_m = [], [], [], []
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt", truncation=True,
                        max_length=max_length)
        enc = {k: v.to(device) for k, v in enc.items()}
        ids = enc["input_ids"]
        S = ids.shape[1]
        if S < 2:
            continue
        pos = _sampled_positions(S, max_scored_positions, ids.device)
        pos = pos[pos < S - 1]
        if pos.numel() == 0:
            continue
        targets = ids[:, pos + 1]

        lp_b = _forward_sampled_logprobs(model, enc, pos)
        with sim.applied():
            lp_m = _forward_sampled_logprobs(model, enc, pos)
        k, a, nb, nm = _pair_metrics(lp_b, lp_m, targets)
        kls.append(k.cpu()); agrees.append(a.cpu())
        nll_b.append(nb.cpu()); nll_m.append(nm.cpu())
        del lp_b, lp_m
    if not kls:
        raise RuntimeError("[Acceptance] no usable held-out prompt "
                           "(all shorter than 2 tokens)")
    sim.assert_applied()

    kl = torch.cat(kls); agree = torch.cat(agrees)
    b = torch.cat(nll_b); m = torch.cat(nll_m)
    base_nll = float(b.mean())
    merged_nll = float(m.mean())
    metrics = AcceptanceMetrics(
        kl=float(kl.mean()),
        kl_p95=float(torch.quantile(kl, 0.95)) if kl.numel() > 1 else float(kl.mean()),
        top1_agree=float(agree.mean()),
        nll_base=base_nll,
        nll_merged=merged_nll,
        rel_nll=(merged_nll - base_nll) / max(abs(base_nll), 1e-6),
        n_prompts=len(kls),
        n_positions=int(kl.numel()),
        seconds=time.perf_counter() - t0,
    )
    if verbose:
        print(f"[Acceptance] {metrics.summary()}", flush=True)
    return metrics


def blame_layers(model, tokenizer, prompts: Sequence[str],
                 clusters_by_layer: Dict[int, List[List[int]]],
                 device: str = "cuda", max_length: int = 512,
                 top_n: int = 0, verbose: bool = True) -> Dict[int, float]:
    layers = sorted(clusters_by_layer)
    if top_n:
        n = max(layers) + 1
        prior = {li: (sum(len(c) for c in cl) - len(cl)) * (n - li)
                 for li, cl in clusters_by_layer.items()}
        layers = sorted(sorted(layers, key=lambda li: -prior[li])[:top_n])

    out: Dict[int, float] = {}
    for li in layers:
        m = measure_plan(model, tokenizer, prompts, clusters_by_layer,
                         device=device, max_length=max_length,
                         restrict_layers=[li], verbose=False)
        out[li] = m.kl
    if verbose and out:
        worst = sorted(out.items(), key=lambda kv: -kv[1])
        line = "  ".join(f"L{li}:{v:.4f}" for li, v in worst[:12])
        print(f"[Acceptance][blame] solo-merge KL by layer (worst first): {line}",
              flush=True)
    return out


@dataclass
class BackoffPolicy:
    step: float = 0.05
    min_target: float = 0.05
    max_rounds: int = 4
    on_exhausted: str = "abort"
    blame_on_failure: bool = True
    blame_top_n: int = 0

    @staticmethod
    def from_env(**overrides) -> "BackoffPolicy":
        def _f(name, cast, default):
            raw = os.environ.get(name)
            try:
                return cast(raw) if raw not in (None, "") else default
            except (TypeError, ValueError):
                raise ValueError(
                    f"[Backoff] {name}={raw!r} is not a valid "
                    f"{cast.__name__}") from None

        p = BackoffPolicy(
            step=_f("CRELAY_HM_BACKOFF_STEP", float, 0.05),
            min_target=_f("CRELAY_HM_BACKOFF_MIN", float, 0.05),
            max_rounds=_f("CRELAY_HM_BACKOFF_ROUNDS", int, 4),
            on_exhausted=os.environ.get("CRELAY_HM_BACKOFF_EXHAUSTED",
                                        "abort").strip().lower(),
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(p, k, v)
        if p.on_exhausted not in ("abort", "ship_last", "ship_none"):
            raise ValueError(f"[Acceptance] on_exhausted={p.on_exhausted!r} "
                             f"is not abort/ship_last/ship_none")
        return p


@dataclass
class GateOutcome:
    per_layer_k: List[int]
    clusters: Dict[int, List[List[int]]]
    result: AcceptanceResult
    history: List[Dict[str, Any]] = field(default_factory=list)
    backed_off: bool = False

    def describe(self, spec: Optional[ModelSpec] = None) -> str:
        r = self.result
        head = ("PASSED" if r.passed else
                ("SHIPPED WITHOUT PASSING" if r.metrics.n_prompts else "NOT RUN"))
        lines = [f"[Acceptance] {head} at target "
                 f"{(r.target or 0):.1%} (achieved {(r.achieved or 0):.1%})",
                 f"[Acceptance] {r.metrics.summary()}"]
        for f in r.failures:
            lines.append(f"[Acceptance]   FAIL: {f}")
        if self.backed_off:
            path = " -> ".join(f"{h['target']:.0%}{'PASS' if h['passed'] else 'x'}"
                               for h in self.history)
            lines.append(f"[Acceptance] backoff path: {path}")
        if r.blame:
            worst = sorted(r.blame.items(), key=lambda kv: -kv[1])[:6]
            lines.append("[Acceptance] worst solo layers: "
                         + ", ".join(f"L{li} KL={v:.4f}" for li, v in worst))
        return "\n".join(lines)


def gate_plan(propose: Callable[[float], Tuple[List[int], Dict[int, List[List[int]]]]],
              evaluate: Callable[[Dict[int, List[List[int]]]], AcceptanceMetrics],
              target: float,
              thresholds: Optional[AcceptanceThresholds] = None,
              backoff: Optional[BackoffPolicy] = None,
              achieved_of: Optional[Callable[[List[int]], float]] = None,
              blame: Optional[Callable[[Dict[int, List[List[int]]]], Dict[int, float]]] = None,
              verbose: bool = True) -> GateOutcome:
    thresholds = thresholds or AcceptanceThresholds()
    backoff = backoff or BackoffPolicy()

    history: List[Dict[str, Any]] = []
    t = float(target)
    last: Optional[Tuple[List[int], Dict[int, List[List[int]]], AcceptanceMetrics, List[str]]] = None
    seen: Dict[Tuple[int, ...], Tuple[AcceptanceMetrics, List[str]]] = {}

    for round_idx in range(max(1, backoff.max_rounds)):
        per_layer_k, clusters = propose(t)
        achieved = achieved_of(per_layer_k) if achieved_of else t
        if not clusters:
            if verbose:
                print(f"[Acceptance] target {t:.1%} proposes no merge; "
                      f"nothing to test", flush=True)
            return GateOutcome(per_layer_k, clusters,
                               AcceptanceResult(True, AcceptanceMetrics(),
                                                [], t, achieved),
                               history, backed_off=round_idx > 0)
        key = tuple(int(x) for x in per_layer_k)
        cached = seen.get(key)
        if verbose:
            print(f"[Acceptance] round {round_idx + 1}: testing target "
                  f"{t:.1%} (achieved {achieved:.1%}, "
                  f"{len(clusters)} merged layers)"
                  + ("  [same plan as an earlier round; reusing its result]"
                     if cached else ""), flush=True)

        if cached is not None:
            metrics, failures = cached[0], list(cached[1])
        else:
            metrics = evaluate(clusters)
            failures = thresholds.check(metrics)
            seen[key] = (metrics, list(failures))
        history.append({"round": round_idx + 1, "target": t,
                        "achieved": achieved, "passed": not failures,
                        "metrics": asdict(metrics), "failures": list(failures)})
        last = (per_layer_k, clusters, metrics, failures)

        if not failures:
            return GateOutcome(
                per_layer_k, clusters,
                AcceptanceResult(True, metrics, [], t, achieved),
                history, backed_off=round_idx > 0)

        if verbose:
            for f in failures:
                print(f"[Acceptance]   REJECTED: {f}", flush=True)

        nxt = round(min(t, achieved) - backoff.step, 6)
        if nxt < backoff.min_target - 1e-9:
            break
        t = nxt
        if verbose:
            print(f"[Acceptance] backing off to {t:.1%}", flush=True)

    per_layer_k, clusters, metrics, failures = last
    blame_map: Dict[int, float] = {}
    if backoff.blame_on_failure and blame is not None:
        try:
            blame_map = blame(clusters)
        except Exception as e:
            print(f"[Acceptance][WARN] blame pass failed: {e}", flush=True)

    achieved = achieved_of(per_layer_k) if achieved_of else t
    result = AcceptanceResult(False, metrics, failures, t, achieved, blame_map)

    if backoff.on_exhausted == "abort":
        msg = ("; ".join(failures)) or "unknown"
        detail = ""
        if blame_map:
            worst = sorted(blame_map.items(), key=lambda kv: -kv[1])[:5]
            detail = ("  Worst layers when merged alone: "
                      + ", ".join(f"L{li} KL={v:.4f}" for li, v in worst)
                      + ". Protect them with --hm-protect-layers and retry.")
        raise MergeRejected(
            f"[Acceptance] no plan passed down to {backoff.min_target:.0%} "
            f"reduction. Last failure at {t:.1%}: {msg}.{detail} "
            f"Override with --hm-accept=off (ships unverified) or relax the "
            f"thresholds explicitly.", result)

    if backoff.on_exhausted == "ship_none":
        n = len(per_layer_k)
        H_kv = max(per_layer_k) if per_layer_k else 0
        print("[Acceptance] exhausted; shipping the UNMERGED model "
              "(on_exhausted=ship_none)", flush=True)
        return GateOutcome([H_kv] * n, {}, result, history, backed_off=True)

    print("[Acceptance][WARN] exhausted; shipping the last plan anyway "
          "(on_exhausted=ship_last). It did NOT pass its acceptance test.",
          flush=True)
    return GateOutcome(per_layer_k, clusters, result, history, backed_off=True)


class MergeRejected(RuntimeError):
    def __init__(self, message: str, result: AcceptanceResult):
        super().__init__(message)
        self.result = result
