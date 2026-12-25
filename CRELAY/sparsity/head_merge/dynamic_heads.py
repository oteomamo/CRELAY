import os
import re
import numpy as np
from typing import List, Dict, Optional, Tuple
from transformers import AutoModelForCausalLM, AutoTokenizer
from .online_heads import compute_clusters as _hm_compute_clusters
from .online_heads import DegenerateFeatures
from .online_heads import evaluate_perplexity
from .utils import get_config_value, resolve_model_architecture
from .online_heads import (
    collect_attention_scores_batch,
    collect_attention_scores_postrope,
)


STRATEGIES = ("median_k", "median_k_lower", "highest_k", "highest_mean_k", "median_k_conservative",
              "min_delta_ppl", "per_method_min_ppl", "median_k_ppl")


def extract_fewshot_prompts_from_task(
    task_name: str,
    num_fewshot: int = 0,
    split: str = "train",
    max_samples: int = 10,
) -> List[str]:
    try:
        from lm_eval import tasks as lme_tasks

        task_manager = lme_tasks.TaskManager()
        task_dict = task_manager.load_task_or_group(task_name)

        if isinstance(task_dict, dict):
            task = list(task_dict.values())[0]
        else:
            task = task_dict

        prompts = []
        docs = []
        try:
            if num_fewshot > 0 and hasattr(task, 'fewshot_docs'):
                docs = list(task.fewshot_docs())[:max_samples]
            elif hasattr(task, 'validation_docs'):
                docs = list(task.validation_docs())[:max_samples]
            elif hasattr(task, 'test_docs'):
                docs = list(task.test_docs())[:max_samples]
            elif hasattr(task, 'training_docs'):
                docs = list(task.training_docs())[:max_samples]
        except Exception as e:
            print(f"[WARNING] Error getting docs: {e}")
            docs = []

        for doc in docs:
            try:
                text = None
                if hasattr(task, 'doc_to_text'):
                    try:
                        text = task.doc_to_text(doc)
                    except Exception:
                        pass
                if not text and hasattr(task, 'doc_to_target'):
                    try:
                        text = task.doc_to_target(doc)
                    except Exception:
                        pass
                if not text and isinstance(doc, dict):
                    for key in ['sentence', 'text', 'question', 'context', 'premise', 'goal', 'input']:
                        if key in doc and doc[key]:
                            text = doc[key]
                            break
                    if not text and 'sentence' in doc:
                        text = doc['sentence']
                        if 'option1' in doc and 'option2' in doc:
                            text = f"{text} Option 1: {doc['option1']} Option 2: {doc['option2']}"
                if not text:
                    text = str(doc)
                if text and isinstance(text, str):
                    text = text.strip()
                    if len(text) > 10:
                        prompts.append(text)
                        if len(prompts) >= max_samples:
                            break
            except Exception as e:
                print(f"[WARNING] Error processing doc: {e}")
                continue

        if prompts:
            print(f"[DynamicHeads] Successfully extracted {len(prompts)} prompts from task '{task_name}'")
            return prompts[:max_samples]
        else:
            raise ValueError(f"Could not extract any valid prompts from task {task_name}")

    except Exception as e:
        print(f"[WARNING] Could not extract prompts from task {task_name}: {e}")
        raise


def _safe_standardize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std < 1e-4, 1.0, std)
    out = (X - mean) / std
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
    return out


def require_feature_cluster_mode() -> None:
    mode = os.environ.get("CRELAY_HM_CLUSTER_MODE", "feature").strip().lower()
    if mode != "feature":
        raise ValueError(
            f"[DynamicHeads] CRELAY_HM_CLUSTER_MODE={mode!r} is not supported: "
            f"the error objective was removed and 'feature' (the "
            f"hierarchical-median vote) is the only cluster mode. Unset the "
            f"variable or set it to 'feature'.")


def generate_dynamic_config(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    prompts: List[str],
    device: str,
    target_layers: List[int],
    max_k: int = 16,
    sim_threshold: float = 0.99,
    attn_window: Optional[int] = 256,
    standardize_features: bool = True,
    selection_strategy: str = "highest_k",
    methods: List[str] = None,
    max_length: Optional[int] = None,
    tp_size: int = 1,
) -> Tuple[List[int], Dict[int, List[List[int]]]]:
    import time

    def _tstamp():
        return time.perf_counter()

    total_start = _tstamp()

    if methods is None:
        methods = ["elbow", "silhouette", "sim"]

    methods = check_vote_settings(selection_strategy, methods)

    model.eval()

    cfg = getattr(model, "config", None)
    n_layers = resolve_model_architecture(model)[2]
    n_heads = int(get_config_value(cfg, "num_attention_heads", 0))

    H_kv = int(
        get_config_value(
            cfg, "num_key_value_heads",
            get_config_value(
                cfg, "num_kv_heads",
                get_config_value(cfg, "n_kv_heads", n_heads)
            )
        )
    )
    eff_max_k = min(max_k if max_k is not None else n_heads, H_kv)

    from .feature_vote import VotePolicy
    policy = VotePolicy.from_env(methods=tuple(methods),
                                 standardize=standardize_features)

    is_gqa = H_kv < n_heads
    arch = "GQA" if is_gqa else "MHA"
    _taus = (f"percentiles {list(policy.sim_percentiles)}"
             if policy.sim_adaptive else f"{list(policy.sim_taus)}")
    print(f"[DynamicHeads] {arch} model detected: H_q={n_heads}, H_kv={H_kv}, "
          f"n_layers={n_layers}")
    print(f"[DynamicHeads] Sim thresholds: {_taus}  "
          f"single_vote={policy.sim_single_vote}  guard={policy.sim_guard}")
    print(f"[DynamicHeads] Using clustering methods: {', '.join(methods)}")
    print(f"[DynamicHeads] Analyzing {len(prompts)} prompts for layers {target_layers}")

    require_feature_cluster_mode()

    from .feature_vote import (apply_k_floor, build_feature_row, cast_ballot,
                               choose_partition, hierarchical_median)

    print(f"[DynamicHeads] cluster_mode=feature  (similarity clustering: "
          f"{', '.join(methods)})")

    if (policy.feat_window, policy.feat_tail, policy.feat_row) != (5, False, "block"):
        print(f"[DynamicHeads] Feature override: "
              f"window={policy.feat_window or 'full'} tail={policy.feat_tail} "
              f"row={policy.feat_row}")

    _collect = (collect_attention_scores_postrope if policy.feat_rope
                else collect_attention_scores_batch)
    print(f"[DynamicHeads] Feature source: "
          f"{'post-RoPE (what the model attends with)' if policy.feat_rope else 'pre-RoPE projections'}")
    _kw = {} if policy.feat_rope else {"batch_size": min(8, len(prompts))}
    attn_by_layer = _collect(
        model,
        tokenizer,
        prompts,
        device,
        target_layers,
        max_length=max_length,
        window_tokens=(None if policy.feat_window == 0 else policy.feat_window),
        use_tail=policy.feat_tail,
        **_kw,
    )

    per_layer_k = [H_kv] * n_layers
    per_layer_clusters: Dict[int, List[List[int]]] = {}
    per_layer_times: Dict[int, float] = {}

    baselines = None
    if selection_strategy in ["min_delta_ppl", "per_method_min_ppl", "median_k_ppl"]:
        print("[PPL] Computing baseline perplexities...", flush=True)
        baselines = []
        for prompt in prompts:
            baselines.append(evaluate_perplexity(
                model, tokenizer, [prompt], device, None, None,
                dtype=model.dtype, max_length=max_length))
        print(f"[PPL] Baseline computed: mean={np.mean(baselines):.3f}")

    def _row(raw, *, pad_to_window=False, where=""):
        return build_feature_row(
            raw, H_kv, feat_row=policy.feat_row, attn_window=attn_window,
            pad_to_window=pad_to_window, allow_nonfinite=policy.allow_nonfinite,
            kv_signature=policy.kv_signature,
            model_dtype=getattr(model, "dtype", "?"), where=where)

    for li in target_layers:
        layer_start = _tstamp()

        rows = [_row(attn_by_layer[li][p], where=f"L{li} p{p}")
                for p in range(len(prompts))]
        ballot = cast_ballot(rows, eff_max_k, H_kv, policy)

        for m in ballot.silent_methods(methods):
            errs = [e for name, lst in ballot.errors.items()
                    if name == m or name.startswith(m + "@") for e in lst]
            print(f"[DynamicHeads][WARN] L{li}: method '{m}' cast NO votes"
                  + (f" — {'; '.join(errs[:3])}" if errs else
                     " (no exception recorded)"), flush=True)
        for name, lst in ballot.errors.items():
            if name != "degenerate" and ballot.voted(name.split('@')[0]):
                print(f"[DynamicHeads][WARN] L{li}: '{name}' failed on some "
                      f"prompts: {'; '.join(lst[:3])}", flush=True)
        if ballot.abstained:
            print(f"[DynamicHeads] L{li}: prompts {ballot.abstained} abstained "
                  f"(every head row identical; no evidence either way)",
                  flush=True)

        if selection_strategy in ("median_k", "median_k_lower"):
            k_selected, per_method = hierarchical_median(ballot, H_kv)
            for m, med in sorted(per_method.items()):
                print(f"[Median-L{li}] {m}: per-prompt={ballot.votes[m]} "
                      f"-> median={med}")
            if per_method:
                print(f"[Median-L{li}] method medians="
                      f"{list(per_method.values())} -> K={k_selected}")
        else:
            k_selected = _select_k_other(
                selection_strategy, ballot, H_kv, li, prompts, baselines,
                model, tokenizer, device, max_length, _row,
                standardize_features, attn_by_layer[li])

        k_selected, k_floor = apply_k_floor(k_selected, ballot, H_kv, policy)
        per_layer_k[li] = k_selected

        aligned = [_row(attn_by_layer[li][p], pad_to_window=True)
                   for p in range(len(prompts))]
        X_avg = np.mean(np.stack(aligned, axis=0), axis=0).astype(np.float32,
                                                                 copy=False)
        if standardize_features:
            X_avg = _safe_standardize(X_avg)

        try:
            clusters = _hm_compute_clusters(X_avg, k_selected, blocks=tp_size)
        except DegenerateFeatures as e:
            print(f"[DynamicHeads][WARN] L{li}: {e}", flush=True)
            print(f"[DynamicHeads] L{li}: leaving unmerged (K={H_kv})",
                  flush=True)
            per_layer_k[li] = H_kv
            per_layer_times[li] = _tstamp() - layer_start
            continue

        if policy.balance_partitions and tp_size == 1:
            clusters, why = choose_partition(X_avg, k_selected, clusters)
            print(f"[DynamicHeads] L{li}: partition {why}")

        if len(clusters) != per_layer_k[li]:
            if tp_size > 1:
                print(f"[DynamicHeads] L{li}: K {per_layer_k[li]} -> "
                      f"{len(clusters)} (tp_size={tp_size} needs >=1 cluster "
                      f"per rank)")
            per_layer_k[li] = len(clusters)
            k_selected = len(clusters)

        flat = [int(h) for cl in clusters for h in cl]
        if sorted(flat) != list(range(H_kv)):
            raise RuntimeError(
                f"[DynamicHeads] Layer {li}: clusters are not a partition of "
                f"range(H_kv={H_kv}): {clusters} (flattened {sorted(flat)})")

        per_layer_clusters[li] = clusters

        taus = (ballot.tau_log[0] if ballot.tau_log else None)
        print(f"[DynamicHeads] Layer {li}: K={k_selected} "
              f"({ballot.summary()})"
              + (f"  taus={taus['taus']} [{taus['source']}]" if taus else ""))

        per_layer_times[li] = _tstamp() - layer_start
        print(f"[DynamicHeads][timer] Layer {li} time: "
              f"{per_layer_times[li]:.3f}s", flush=True)

    total_elapsed = _tstamp() - total_start
    print("[DynamicHeads][timer] Summary:")
    print(f"  Total DynamicHeads time: {total_elapsed:.3f}s")
    for li in target_layers:
        if li in per_layer_times:
            print(f"  Layer {li}: {per_layer_times[li]:.3f}s")

    total_original = len(target_layers) * H_kv
    total_reduced = sum(per_layer_k[li] for li in target_layers)
    print(f"\n[DynamicHeads] {arch} Summary:")
    print(f"  Original KV heads: {total_original}")
    print(f"  Reduced KV heads: {total_reduced}")
    print(f"  Reduction over the clustered window: "
          f"{100 * (1 - total_reduced / max(1, total_original)):.1f}%")
    print(f"  K range: {min(per_layer_k[li] for li in target_layers)}-"
          f"{max(per_layer_k[li] for li in target_layers)}")

    return per_layer_k, per_layer_clusters


def check_vote_settings(strategy, methods):
    from .feature_vote import VALID_METHODS
    if strategy not in STRATEGIES and not re.fullmatch(r"percentile_k:\d+(\.\d+)?", strategy):
        raise ValueError(f"Unknown selection strategy {strategy!r}. Valid options: "
                         f"{', '.join(STRATEGIES)}, percentile_k:<number>")
    names = [m.strip().lower() for m in methods if m.strip()]
    unknown = [m for m in names if m not in VALID_METHODS]
    if unknown or not names:
        raise ValueError(f"Unknown vote methods {unknown or methods}. Valid options: "
                         f"{', '.join(VALID_METHODS)}")
    return names


def _select_k_other(strategy, ballot, H_kv, li, prompts, baselines, model,
                    tokenizer, device, max_length, row_fn, standardize,
                    raw_rows):
    votes = ballot.votes

    def _flat():
        out = []
        for arr in votes.values():
            out.extend(arr)
        return out

    if strategy == "highest_k":
        allk = _flat()
        return int(max(allk)) if allk else H_kv

    if strategy == "highest_mean_k":
        if not votes:
            return H_kv
        return int(max(int(np.round(np.mean(v))) for v in votes.values() if v))

    if strategy == "median_k_conservative":
        allk = sorted(_flat())
        return allk[len(allk) // 2] if allk else H_kv

    if strategy.startswith("percentile_k:"):
        try:
            p = float(strategy.split(":", 1)[1])
        except Exception:
            p = 75.0
        allk = _flat()
        return int(np.percentile(allk, p)) if allk else H_kv

    if strategy in ("min_delta_ppl", "per_method_min_ppl", "median_k_ppl"):
        return _select_k_by_ppl(strategy, ballot, H_kv, li, prompts, baselines,
                                model, tokenizer, device, max_length, row_fn,
                                standardize, raw_rows)

    raise ValueError(f"Unknown selection strategy {strategy!r}")


def _select_k_by_ppl(strategy, ballot, H_kv, li, prompts, baselines, model,
                     tokenizer, device, max_length, row_fn, standardize,
                     raw_rows):
    votes = ballot.votes
    print(f"[PPL-L{li}] ", end="", flush=True)

    def _ppl_for(k_val, p_idx):
        X = row_fn(raw_rows[p_idx])
        if standardize:
            X = _safe_standardize(X)
        clusters = _hm_compute_clusters(X, k_val)
        return evaluate_perplexity(model, tokenizer, [prompts[p_idx]], device,
                                   li, clusters, dtype=model.dtype,
                                   max_length=max_length) - baselines[p_idx]

    if strategy == "min_delta_ppl":
        best = None
        for name, ks in votes.items():
            for p_idx, k_val in enumerate(ks):
                d = _ppl_for(k_val, p_idx)
                if best is None or d < best[1]:
                    best = (k_val, d)
        return best[0] if best else H_kv

    if strategy == "per_method_min_ppl":
        picks = []
        for name, ks in votes.items():
            cand = [(k_val, _ppl_for(k_val, p_idx))
                    for p_idx, k_val in enumerate(ks)]
            if cand:
                picks.append(min(cand, key=lambda t: t[1])[0])
        return int(np.median(picks)) if picks else H_kv

    allk = sorted(v for arr in votes.values() for v in arr)
    if not allk:
        return H_kv
    n = len(allk)
    if n % 2 == 1:
        return allk[n // 2]
    lo, hi = allk[n // 2 - 1], allk[n // 2]
    if lo == hi:
        return lo
    return lo if _ppl_for(lo, 0) <= _ppl_for(hi, 0) else hi


def create_config_from_task(
    model_id: str,
    task_name: str,
    device: str = "cuda:0",
    dtype: str = "float16",
    layers_spec: Optional[str] = None,
    max_k: int = 16,
    num_fewshot: int = 0,
    max_prompts: int = 10,
    selection_strategy: str = "highest_k",
    methods: List[str] = None,
) -> Tuple[List[int], Dict[int, List[List[int]]], AutoModelForCausalLM, AutoTokenizer]:
    from transformers import AutoConfig
    from .refit import check_served_plan
    from .utils import resolve_calibration_dtype
    check_served_plan(model_id)
    torch_dtype = resolve_calibration_dtype(
        AutoConfig.from_pretrained(model_id, trust_remote_code=True),
        requested=dtype)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        attn_implementation="eager"
    ).to(device).eval()

    from .online_heads import parse_layers_spec
    n_layers = resolve_model_architecture(model)[2]

    target_layers = parse_layers_spec(layers_spec, n_layers)

    prompts = extract_fewshot_prompts_from_task(
        task_name, num_fewshot, max_samples=max_prompts
    )

    if not prompts:
        raise ValueError(f"Could not extract prompts from task {task_name}")

    print(f"[DynamicHeads] Extracted {len(prompts)} prompts from task '{task_name}'")

    per_layer_k, per_layer_clusters = generate_dynamic_config(
        model, tokenizer, prompts, device, target_layers,
        max_k=max_k, selection_strategy=selection_strategy,
        methods=methods
    )

    return per_layer_k, per_layer_clusters, model, tokenizer


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Generate dynamic head-merge config from lm-eval task")
    ap.add_argument("--model-id", default="meta-llama/Llama-2-7b-hf")
    ap.add_argument("--task", required=True, help="lm-eval task name (e.g., 'piqa')")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--layers", type=str, default="[5,31]")
    ap.add_argument("--max-k", type=int, default=16)
    ap.add_argument("--max-prompts", type=int, default=10)
    ap.add_argument("--num-fewshot", type=int, default=0)
    ap.add_argument("--strategy", default="highest_k",
                    choices=["highest_k", "median_k", "median_k_lower", "median_k_conservative",
                             "median_k_ppl", "min_delta_ppl", "per_method_min_ppl", "highest_mean_k"])
    ap.add_argument("--output", type=str, help="Optional: save config to JSON")

    args = ap.parse_args()

    per_layer_k, per_layer_clusters, _model, _tok = create_config_from_task(
        model_id=args.model_id,
        task_name=args.task,
        device=args.device,
        dtype=args.dtype,
        layers_spec=args.layers,
        max_k=args.max_k,
        num_fewshot=args.num_fewshot,
        max_prompts=args.max_prompts,
        selection_strategy=args.strategy,
    )

    print(f"\n[DynamicHeads] Generated configuration:")
    print(f"K per layer: {per_layer_k}")

    if args.output:
        import os
        os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else ".", exist_ok=True)

        config = {
            "per_layer_k": per_layer_k,
            "clusters": {str(li): clusters for li, clusters in per_layer_clusters.items()}
        }

        with open(args.output, "w") as f:
            json.dump(config, f, indent=2)

        print(f"[DynamicHeads] Saved configuration to {args.output}")