from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .acceptance import (AcceptanceThresholds, BackoffPolicy, GateOutcome,
                         blame_layers, gate_plan, measure_plan)
from .arch import ModelSpec, resolve_model_spec
from .eligibility import (FencePolicy, FenceReport, allocate_proportional,
                          evaluate_fence, summarize_plan)


@dataclass
class PlanRequest:
    target_reduction: Optional[float] = None
    layers_spec: Optional[str] = None
    fence: FencePolicy = field(default_factory=FencePolicy)
    thresholds: AcceptanceThresholds = field(default_factory=AcceptanceThresholds)
    backoff: BackoffPolicy = field(default_factory=BackoffPolicy)
    accept: bool = True
    holdout_prompts: Sequence[str] = ()
    accept_max_length: int = 512
    tp_size: int = 1
    max_length: Optional[int] = None
    device: str = "cuda:0"
    max_k: Optional[int] = None
    k_floor: int = 1
    methods: Sequence[str] = ("elbow", "silhouette", "sim")
    strategy: str = "median_k"
    standardize: bool = True

    @staticmethod
    def from_env(**overrides) -> "PlanRequest":
        from .dynamic_heads import require_feature_cluster_mode

        require_feature_cluster_mode()
        req = PlanRequest(
            fence=FencePolicy.from_env(),
            thresholds=AcceptanceThresholds.from_env(),
            backoff=BackoffPolicy.from_env(),
            accept=os.environ.get("CRELAY_HM_ACCEPT", "1").strip().lower()
            not in ("0", "off", "false", "no"),
        )
        for k, v in overrides.items():
            if v is not None:
                setattr(req, k, v)
        return req


@dataclass
class MergePlan:
    per_layer_k: List[int]
    clusters: Dict[int, List[List[int]]]
    spec: ModelSpec = field(repr=False, default=None)
    fence: FenceReport = field(repr=False, default=None)
    provenance: Dict[str, Any] = field(default_factory=dict)
    gate: Optional[GateOutcome] = field(repr=False, default=None)

    @property
    def achieved(self) -> float:
        tot = sum(l.H_kv for l in self.spec.layers if l.mergeable)
        if not tot:
            return 0.0
        kept = sum(self.per_layer_k[l.index] for l in self.spec.layers
                   if l.mergeable)
        return 1.0 - kept / tot

    @property
    def merged_layers(self) -> List[int]:
        return sorted(li for li, cl in self.clusters.items()
                      if cl and len(cl) < self.spec.H_kv)

    def validate(self) -> None:
        H_kv = self.spec.H_kv
        if len(self.per_layer_k) != self.spec.n_layers:
            raise ValueError(
                f"[Planner] per_layer_k has {len(self.per_layer_k)} entries for "
                f"a {self.spec.n_layers}-layer model")
        for li, cl in self.clusters.items():
            flat = sorted(int(h) for c in cl for h in c)
            if flat != list(range(H_kv)):
                raise ValueError(
                    f"[Planner] L{li}: clusters are not a partition of "
                    f"range({H_kv}): {cl}")
            if len(cl) != self.per_layer_k[li]:
                raise ValueError(
                    f"[Planner] L{li}: {len(cl)} clusters but per_layer_k says "
                    f"{self.per_layer_k[li]}; the two are consumed together "
                    f"downstream and must agree")
            if not self.spec.layers[li].mergeable:
                raise ValueError(
                    f"[Planner] L{li} is not mergeable "
                    f"({self.spec.layers[li].kind}) but carries a cluster plan")
        for li in range(self.spec.n_layers):
            if li not in self.clusters and self.per_layer_k[li] != H_kv:
                raise ValueError(
                    f"[Planner] L{li}: per_layer_k={self.per_layer_k[li]} < "
                    f"H_kv={H_kv} but no cluster file would be written; the "
                    f"worker would fall back to a contiguous partition")

    def describe(self, context_len: int = 4096) -> str:
        lines = [summarize_plan(self.spec, self.per_layer_k, context_len)]
        if self.gate is not None:
            lines.append(self.gate.describe(self.spec))
        return "\n".join(lines)

    def save(self, out_dir) -> Path:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "per_layer_k.json").write_text(json.dumps(self.per_layer_k))
        for li, cl in self.clusters.items():
            (d / f"layer_{li}_out_cluster.json").write_text(json.dumps(cl))
        meta = dict(self.provenance)
        meta.update({
            "per_layer_k": self.per_layer_k,
            "achieved": self.achieved,
            "merged_layers": self.merged_layers,
            "n_layers": self.spec.n_layers,
            "H_q": self.spec.H_q,
            "H_kv": self.spec.H_kv,
            "model": self.spec.model_id,
            "model_type": self.spec.model_type,
            "attention_pattern": self.spec.pattern_string(),
        })
        if self.gate is not None:
            meta["acceptance"] = self.gate.result.to_dict()
            meta["acceptance_history"] = self.gate.history
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
        return d


def _proposer_feature(model, tokenizer, spec: ModelSpec,
                      eligible: Sequence[int], prompts: Sequence[str],
                      req: PlanRequest):
    from .dynamic_heads import generate_dynamic_config
    from .online_heads import compute_clusters

    proposal_k, proposal_clusters = generate_dynamic_config(
        model=model, tokenizer=tokenizer, prompts=list(prompts),
        device=req.device, target_layers=list(eligible),
        max_k=req.max_k or min(32, spec.H_kv),
        selection_strategy=req.strategy, methods=list(req.methods),
        max_length=req.max_length, tp_size=req.tp_size,
    )

    features = _capture_kv_features(model, tokenizer, prompts, eligible, req,
                                    spec)

    def propose(target: Optional[float]):
        if not target:
            per_layer_k = [l.H_kv for l in spec.layers]
            clusters = {}
            for li in eligible:
                if li < len(proposal_k) and proposal_k[li] < spec.H_kv:
                    cl = proposal_clusters.get(li)
                    if cl:
                        per_layer_k[li] = len(cl)
                        clusters[li] = [list(c) for c in cl]
            return per_layer_k, clusters

        per_layer_k = allocate_proportional(spec, eligible, proposal_k,
                                            float(target),
                                            k_floor=req.k_floor)
        clusters = {}
        for li in eligible:
            k = per_layer_k[li]
            if k >= spec.H_kv:
                continue
            if k == proposal_k[li] and proposal_clusters.get(li):
                cl = [list(c) for c in proposal_clusters[li]]
            else:
                cl = compute_clusters(features[li], k, blocks=req.tp_size)
            per_layer_k[li] = len(cl)
            clusters[li] = cl
        return per_layer_k, clusters

    detail = {"mode": "feature", "strategy": req.strategy,
              "methods": list(req.methods),
              "proposal_k": list(proposal_k)}
    return propose, detail


def _capture_kv_features(model, tokenizer, prompts, layers, req: PlanRequest,
                         spec: ModelSpec) -> Dict[int, np.ndarray]:
    from .capture import capture_qkv

    qkv = capture_qkv(model, tokenizer, list(prompts), list(layers),
                      device=req.device, max_length=req.max_length or 256)
    out: Dict[int, np.ndarray] = {}
    for li, (_q, k, v, _s) in qkv.items():
        f = torch_cat_stats(k, v)
        out[li] = f
    missing = [li for li in layers if li not in out]
    if missing:
        raise RuntimeError(
            f"[Planner] no activation capture for layers {missing}; cannot "
            f"re-cluster them at a different K")
    return out


def torch_cat_stats(k, v) -> np.ndarray:
    import torch

    with torch.no_grad():
        km = k.float().mean(dim=1)
        vm = v.float().mean(dim=1)
        f = torch.cat([km, vm], dim=-1)
    return f.cpu().numpy().astype(np.float32, copy=False)


def build_merge_plan(model, tokenizer, prompts: Sequence[str],
                     req: Optional[PlanRequest] = None,
                     model_id: Optional[str] = None,
                     verbose: bool = True) -> MergePlan:
    req = req or PlanRequest.from_env()
    spec = resolve_model_spec(model, model_id=model_id)
    if verbose:
        print(spec.describe(), flush=True)

    restrict = None
    if req.layers_spec:
        from .utils import parse_layers_spec
        restrict = parse_layers_spec(req.layers_spec, spec.n_layers)
    fence = evaluate_fence(spec, req.fence, restrict_to=restrict)
    if verbose:
        print(fence.describe(), flush=True)
    if not fence.eligible:
        raise ValueError(
            "[Planner] the fence left no eligible layer. Loosen "
            "--hm-fence-shallow, drop --hm-protect-layers, or widen "
            "--hm-dynamic-layers.")

    propose, detail = _proposer_feature(model, tokenizer, spec,
                                        fence.eligible, prompts, req)

    provenance: Dict[str, Any] = {
        "mode": "crelay_feature",
        "target": req.target_reduction,
        "calibration_prompts": len(prompts),
        "fence": {"policy": asdict(req.fence),
                  "eligible": fence.eligible,
                  "layers_spec": fence.layers_spec(),
                  "blocked_by": {k: v for k, v in fence.by_rule().items()}},
        "cluster": detail,
        "tp_size": req.tp_size,
    }

    def achieved_of(per_layer_k: Sequence[int]) -> float:
        tot = sum(l.H_kv for l in spec.layers if l.mergeable)
        if not tot:
            return 0.0
        return 1.0 - sum(per_layer_k[l.index] for l in spec.layers
                         if l.mergeable) / tot

    gate: Optional[GateOutcome] = None
    if not req.accept or not req.target_reduction:
        if req.accept and not req.target_reduction:
            print("[Planner][NOTE] no --hm-target-reduction, so there is no "
                  "budget to back off; the acceptance test still runs but a "
                  "failure cannot be repaired by retreating.", flush=True)
        per_layer_k, clusters = propose(req.target_reduction)
        if req.accept and req.holdout_prompts and clusters:
            m = measure_plan(model, tokenizer, list(req.holdout_prompts),
                             clusters, device=req.device,
                             max_length=req.accept_max_length)
            failures = req.thresholds.check(m)
            from .acceptance import AcceptanceResult
            gate = GateOutcome(per_layer_k, clusters,
                               AcceptanceResult(not failures, m, failures,
                                                req.target_reduction,
                                                achieved_of(per_layer_k)))
            if failures:
                print("[Planner][WARN] the plan did not pass its acceptance "
                      "test and no budget was given to retreat with:", flush=True)
                for f in failures:
                    print(f"[Planner][WARN]   {f}", flush=True)
    else:
        if not req.holdout_prompts:
            raise ValueError(
                "[Planner] the acceptance gate needs held-out prompts distinct "
                "from the calibration set. Pass holdout_prompts, or disable the "
                "gate with --hm-accept=off and accept that the reduction ships "
                "unmeasured.")
        overlap = set(req.holdout_prompts) & set(prompts)
        if overlap:
            print(f"[Planner][WARN] {len(overlap)} held-out prompt(s) also "
                  f"appear in the calibration set; the acceptance test is "
                  f"measuring on its own training data.", flush=True)

        gate = gate_plan(
            propose,
            lambda cl: measure_plan(model, tokenizer,
                                    list(req.holdout_prompts), cl,
                                    device=req.device,
                                    max_length=req.accept_max_length,
                                    verbose=False),
            target=float(req.target_reduction),
            thresholds=req.thresholds,
            backoff=req.backoff,
            achieved_of=achieved_of,
            blame=lambda cl: blame_layers(model, tokenizer,
                                          list(req.holdout_prompts), cl,
                                          device=req.device,
                                          max_length=req.accept_max_length,
                                          top_n=req.backoff.blame_top_n),
            verbose=verbose,
        )
        per_layer_k, clusters = gate.per_layer_k, gate.clusters

    plan = MergePlan(per_layer_k=list(per_layer_k),
                     clusters={int(k): v for k, v in clusters.items()},
                     spec=spec, fence=fence, provenance=provenance, gate=gate)
    plan.validate()
    if verbose:
        print(plan.describe(), flush=True)
    return plan
