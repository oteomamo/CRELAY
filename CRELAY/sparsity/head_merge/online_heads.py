import torch

from .utils import (
    get_config_value as _utils_get_config_value,
    get_attention_modules as _utils_get_attention_modules,
    parse_layers_spec as _utils_parse_layers_spec,
    to_float32_numpy as _utils_to_float32_numpy,
    to_contiguous_float32 as _utils_to_contiguous_float32,
)
import numpy as np
import os
import json
import time

from contextlib import nullcontext
from typing import List, Optional, Tuple, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.spatial.distance import pdist, squareform
from collections import defaultdict
from joblib import Parallel, delayed
import math
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
try:
    torch.set_float32_matmul_precision("high")
except Exception:
    pass

_as_float32_np = _utils_to_float32_numpy
_ascontig32 = _utils_to_contiguous_float32

parse_layers_spec = _utils_parse_layers_spec

def _tstamp():
    return time.perf_counter()

def _dbg_on():
    v = os.getenv("CRELAY_DEBUG_BATCH", "")
    return v not in ("", "0", "false", "False")
def _dprint(msg):
    if _dbg_on():
        print(msg)

_ENC_CACHE = {}
_ENC_CACHE_MAX = 512
def _encode_cached(tokenizer, text, device, max_length=None):
    key = (getattr(tokenizer, "name_or_path", ""), type(tokenizer).__name__,
           str(device), text, max_length)
    if key not in _ENC_CACHE:
        if len(_ENC_CACHE) >= _ENC_CACHE_MAX:
            _ENC_CACHE.clear()
        _ENC_CACHE[key] = _encode(tokenizer, text, device, max_length=max_length)
    return _ENC_CACHE[key]

def _agg_best_method_lowest_delta(stats, n_heads):
    best = None
    for m, d in stats.items():
        if not d["deltas"]:
            continue
        mean_delta = float(np.mean(d["deltas"]))
        if best is None or mean_delta < best["mean_delta"]:
            best = {
                "method": m,
                "mean_delta": mean_delta,
                "se_delta": (float(np.std(d["deltas"], ddof=1)) / math.sqrt(len(d["deltas"]))) if len(d["deltas"]) > 1 else 0.0,
                "mean_k": int(round(np.mean(d["ks"]))),
                "median_k": int(np.median(d["ks"])),
                "comp": float(np.mean(np.array(d["ks"]) / n_heads)),
                "n": len(d["deltas"]),
            }
    return best



def _agg_best_method_tiebreaker(stats, n_heads, delta_tolerance=0.5):
    best = None
    for m, d in stats.items():
        if not d["deltas"]:
            continue
        mean_delta = float(np.mean(d["deltas"]))
        mean_k = float(np.mean(d["ks"]))
        if best is None or mean_delta < best["mean_delta"] - delta_tolerance or \
           (abs(mean_delta - best["mean_delta"]) < delta_tolerance and mean_k > best["mean_k"]):
            best = {
                "method": m,
                "mean_delta": mean_delta,
                "se_delta": (float(np.std(d["deltas"], ddof=1)) / math.sqrt(len(d["deltas"]))) if len(d["deltas"]) > 1 else 0.0,
                "mean_k": int(round(mean_k)),
                "median_k": int(np.median(d["ks"])),
                "comp": float(np.mean(np.array(d["ks"]) / n_heads)),
                "n": len(d["deltas"]),
            }
    return best


def _k_summary_for_layer(stats_for_layer: dict) -> dict:
    out = {}
    for m, d in stats_for_layer.items():
        ks = d.get("ks", [])
        if not ks:
            continue
        ks_arr = np.asarray(ks, dtype=np.int32)
        out[m] = {
            "median": int(np.median(ks_arr)),
            "mean": int(round(np.mean(ks_arr))),
            "max": int(np.max(ks_arr)),
            "min": int(np.min(ks_arr)),
            "n": int(len(ks_arr)),
        }
    return out


def _format_method_k_parts(method_ks: dict, order=("sim","elbow","silhouette")) -> str:
    parts = []
    for m in order:
        if m in method_ks:
            md = method_ks[m]
            parts.append(f"{m}=med:{md['median']} max:{md['max']}")
    return ", ".join(parts)

def _batch_cluster_layers(
    *,
    prompts,
    target_layers,
    features_by_layer_prompt,
    n_heads,
    H_kv,
    max_k,
    sim_threshold,
    cluster_elbow,
    cluster_silhouette,
    cluster_similarity_threshold,
):
    print(f"[Batch] Running clustering methods for all prompts...")

    effective_sim_threshold = sim_threshold
    effective_max_k = max_k

    clustering_results = {li: defaultdict(dict) for li in target_layers}

    for li in target_layers:
        print(f"  Layer {li}: ", end="", flush=True)

        features_for_clustering = {
            p_idx: features_by_layer_prompt[li][p_idx]
            for p_idx in range(len(prompts))
        }

        print("elbow...", end="", flush=True)

        H_layer = features_for_clustering[0].shape[0]
        max_k_eff = min(effective_max_k, H_layer)

        def _elbow_for_prompt(p_idx: int):
            X = features_for_clustering[p_idx]
            k = cluster_elbow(X, max_k_eff)
            return p_idx, k

        elbow_results = Parallel(n_jobs=-1, prefer="threads")(
            delayed(_elbow_for_prompt)(p_idx) for p_idx in range(len(prompts))
        )
        for p_idx, k in elbow_results:
            clustering_results[li]["elbow"][p_idx] = (k, None)

        print("silhouette...", end="", flush=True)
        for p_idx in range(len(prompts)):
            X = features_for_clustering[p_idx]
            k = cluster_silhouette(X, effective_max_k)
            clustering_results[li]["silhouette"][p_idx] = (k, None)

        print("sim...", end="", flush=True)
        for p_idx in range(len(prompts)):
            X = features_for_clustering[p_idx]
            k, clusters = cluster_similarity_threshold(X, effective_sim_threshold)
            clustering_results[li]["sim"][p_idx] = (k, clusters)

        print(" done")
    return clustering_results



def _print_layer_decision(li: int,
                          best_choice: dict,
                          method_ks: dict,
                          clusters: list[list[int]],
                          print_mode: str = "none"):
    chosen_k = int(best_choice.get("median_k", best_choice.get("mean_k", len(clusters))))
    chosen_k = max(chosen_k, len(clusters))

    header = f"[DynamicHeads] Layer {li}: K={chosen_k} ({_format_method_k_parts(method_ks)})"
    print(header, flush=True)

    if print_mode == "sizes":
        sizes = [len(c) for c in clusters]
        print(f"    clusters (sizes): {sizes}", flush=True)
    elif print_mode == "full":
        cluster_str = " ".join([f"C{i}:{c}" for i, c in enumerate(clusters)])
        print(f"    clusters (heads): {cluster_str}", flush=True)


def _snapshot_attn(attn_module):
    snap = {}
    if hasattr(attn_module, "k_proj"):
        snap["k"] = attn_module.k_proj.weight.detach().cpu().clone()
    if hasattr(attn_module, "v_proj"):
        snap["v"] = attn_module.v_proj.weight.detach().cpu().clone()
    return snap


def _restore_attn(attn_module, snap):
    with torch.no_grad():
        if "k" in snap:
            attn_module.k_proj.weight.copy_(
                snap["k"].to(attn_module.k_proj.weight.dtype).to(attn_module.k_proj.weight.device)
            )
        if "v" in snap:
            attn_module.v_proj.weight.copy_(
                snap["v"].to(attn_module.v_proj.weight.dtype).to(attn_module.v_proj.weight.device)
            )


def _merge_heads_in_attn(attn_module, config, clusters):
    def _merge_projection(W: torch.Tensor, n_heads_for_proj: int, cluster_indices: list[list[int]]):
        out_features, hidden_in = W.shape
        if n_heads_for_proj <= 0:
            return
        if out_features % n_heads_for_proj != 0:
            return
        head_dim_proj = out_features // n_heads_for_proj
        with torch.no_grad():
            for cluster in cluster_indices:
                if len(cluster) <= 1:
                    continue
                rows = []
                for h in cluster:
                    if 0 <= h < n_heads_for_proj:
                        r0, r1 = h * head_dim_proj, (h + 1) * head_dim_proj
                        rows.append(W[r0:r1, :])
                if not rows:
                    continue
                avg = torch.stack(rows, dim=0).mean(dim=0)
                for h in cluster:
                    if 0 <= h < n_heads_for_proj:
                        r0, r1 = h * head_dim_proj, (h + 1) * head_dim_proj
                        W[r0:r1, :].copy_(avg)

    H_q  = _utils_get_config_value(config, "num_attention_heads")
    H_kv = _utils_get_config_value(config, "num_key_value_heads", H_q)
    if H_q is None:
        raise ValueError("Config missing num_attention_heads.")

    is_gqa = (H_kv is not None) and (int(H_kv) < int(H_q))
    H_q  = int(H_q)
    H_kv = int(H_kv if H_kv is not None else H_q)

    with torch.no_grad():
        nk = H_kv if is_gqa else H_q

        if hasattr(attn_module, "k_proj") and attn_module.k_proj is not None:
            Wk = attn_module.k_proj.weight
            _merge_projection(Wk, nk, clusters)

        if hasattr(attn_module, "v_proj") and attn_module.v_proj is not None:
            Wv = attn_module.v_proj.weight
            _merge_projection(Wv, nk, clusters)


def install_hf_cache_reduction_hooks(model, per_layer_k, per_layer_clusters):
    import torch
    import torch.nn as nn

    attn_modules = []
    for name, module in model.named_modules():
        if hasattr(module, 'k_proj') and hasattr(module, 'v_proj'):
            attn_modules.append((name, module))

    def create_forward_hook(layer_idx, k_reduced, clusters):
        def forward_hook(module, input, output):
            if hasattr(module, '_merged_k_proj') and hasattr(module, '_merged_v_proj'):
                return output

            k_weight = module.k_proj.weight
            v_weight = module.v_proj.weight

            hidden_dim = k_weight.shape[1]
            head_dim = module.head_dim if hasattr(module, 'head_dim') else k_weight.shape[0] // module.num_key_value_heads

            k_merged_weights = []
            v_merged_weights = []

            for cluster in clusters:
                cluster_k_weights = []
                cluster_v_weights = []
                for h in cluster:
                    start_idx = h * head_dim
                    end_idx = (h + 1) * head_dim
                    cluster_k_weights.append(k_weight[start_idx:end_idx])
                    cluster_v_weights.append(v_weight[start_idx:end_idx])

                avg_k = torch.stack(cluster_k_weights).mean(dim=0)
                avg_v = torch.stack(cluster_v_weights).mean(dim=0)
                k_merged_weights.append(avg_k)
                v_merged_weights.append(avg_v)

            new_k_weight = torch.cat(k_merged_weights, dim=0)
            new_v_weight = torch.cat(v_merged_weights, dim=0)

            module._merged_k_proj = nn.Linear(hidden_dim, k_reduced * head_dim, bias=module.k_proj.bias is not None)
            module._merged_v_proj = nn.Linear(hidden_dim, k_reduced * head_dim, bias=module.v_proj.bias is not None)

            module._merged_k_proj.weight.data = new_k_weight
            module._merged_v_proj.weight.data = new_v_weight

            if module.k_proj.bias is not None:
                k_bias_merged = []
                v_bias_merged = []
                for cluster in clusters:
                    k_bias_cluster = []
                    v_bias_cluster = []
                    for h in cluster:
                        start_idx = h * head_dim
                        end_idx = (h + 1) * head_dim
                        k_bias_cluster.append(module.k_proj.bias[start_idx:end_idx])
                        v_bias_cluster.append(module.v_proj.bias[start_idx:end_idx])
                    k_bias_merged.append(torch.stack(k_bias_cluster).mean(dim=0))
                    v_bias_merged.append(torch.stack(v_bias_cluster).mean(dim=0))

                module._merged_k_proj.bias.data = torch.cat(k_bias_merged)
                module._merged_v_proj.bias.data = torch.cat(v_bias_merged)

            module._merged_k_proj = module._merged_k_proj.to(module.k_proj.weight.device)
            module._merged_v_proj = module._merged_v_proj.to(module.v_proj.weight.device)

            module.k_proj = module._merged_k_proj
            module.v_proj = module._merged_v_proj

            if hasattr(module, 'num_key_value_heads'):
                module._original_num_kv_heads = module.num_key_value_heads
                module.num_key_value_heads = k_reduced

            return output

        return forward_hook

    for idx, (name, module) in enumerate(attn_modules):
        if idx < len(per_layer_k) and idx < len(per_layer_clusters):
            k_reduced = per_layer_k[idx]
            clusters = per_layer_clusters[idx]

            hook = create_forward_hook(idx, k_reduced, clusters)
            module.register_forward_hook(hook)

    print(f"[Cache Reduction] Installed hooks on {len(attn_modules)} attention layers")
    return model

def measure_model_cache_memory(model, tokenizer, prompt="Hello, this is a test", max_length=100, device="cuda"):
    import torch
    import gc

    torch.cuda.empty_cache()
    gc.collect()
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats(device)
    baseline_mem = torch.cuda.memory_allocated(device) / 1024**3

    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    with torch.no_grad():
        _ = model.generate(
            **inputs,
            max_length=max_length,
            use_cache=True,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    torch.cuda.synchronize()
    peak_mem = torch.cuda.max_memory_allocated(device) / 1024**3
    cache_mem = peak_mem - baseline_mem

    cache_tensors = []
    for name, module in model.named_modules():
        if hasattr(module, 'k_proj') and hasattr(module, 'v_proj'):
            k_shape = module.k_proj.weight.shape
            v_shape = module.v_proj.weight.shape
            cache_tensors.append({
                'layer': name,
                'k_shape': k_shape,
                'v_shape': v_shape,
                'k_params': k_shape[0] * k_shape[1],
                'v_params': v_shape[0] * v_shape[1]
            })

    return {
        'baseline_memory_gb': baseline_mem,
        'peak_memory_gb': peak_mem,
        'cache_memory_gb': cache_mem,
        'cache_tensors': cache_tensors
    }

def run_by_category(
    model_id: str = "meta-llama/Llama-2-7b-hf",
    device: str = "cuda:0",
    dtype: str = "float16",
    prompts_by_category: Dict[str, List[str]] | None = None,
    max_k: int = 16,
    sim_threshold: float = 0.9,
    layers_spec: Optional[str] = None,
    max_length: Optional[int] = None,
    standardize_features: bool = True,
    attn_window: Optional[int] = 256,
    attn_batch_size: int = 8,
):
    import time
    from joblib import Parallel, delayed

    def _tstamp():
        return time.perf_counter()

    if prompts_by_category is None:
        prompts_by_category = {}

    torch_dtype = {
        "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32
    }.get(dtype.lower(), torch.float16)

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch_dtype, low_cpu_mem_usage=True, attn_implementation="eager"
    ).to(device).eval()
    model.config.pad_token_id = tokenizer.pad_token_id

    n_layers = _utils_get_config_value(model.config, "num_hidden_layers")
    n_heads  = _utils_get_config_value(model.config, "num_attention_heads")
    n_kv     = _utils_get_config_value(model.config, "num_key_value_heads", n_heads)
    if n_layers is None or n_heads is None:
        raise ValueError("Could not resolve num_hidden_layers/num_attention_heads from config/text_config")

    if n_kv is not None and n_kv < n_heads:
        del model
        torch.cuda.empty_cache()
        raise NotImplementedError(
            f"[online_heads] this legacy category runner only supports MHA "
            f"(H_q == H_kv); {model_id} is GQA (H_q={n_heads}, H_kv={n_kv}). "
            f"Use the supported entry point instead:\n"
            f"    python -m CRELAY.cli.vllm_hm --model-id {model_id} "
            f"--hm-enable --hm-dynamic ...")

    target_layers = parse_layers_spec(layers_spec, n_layers)

    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    overall_layer_stats = {li: defaultdict(lambda: {"deltas": [], "ks": []}) for li in target_layers}
    last_attn_by_layer_for_safest = None

    for cat, prompts in prompts_by_category.items():
        if not prompts:
            continue

        cat_timer_start = _tstamp()

        print("\n" + "=" * 100)
        print(
            f"Category: {cat}  |  {len(prompts)} prompts  |  "
            f"Layers: {layers_spec or f'[{target_layers[0]},{target_layers[-1]}]'}  |  "
            f"H={n_heads}  |  dtype={dtype}"
        )
        print("=" * 100)

        attn_by_layer = collect_attention_scores_batch(
            model, tokenizer, prompts, device, target_layers,
            max_length=max_length, batch_size=attn_batch_size,
            window_tokens=(None if (attn_window in (None, 0)) else attn_window),
            use_tail=True,
        )

        print(f"\n[Batch] Preparing features for all {len(prompts)} prompts...")
        features_by_layer_prompt = {}
        for li in target_layers:
            features_by_layer_prompt[li] = {}
            for p_idx in range(len(prompts)):
                row = attn_by_layer[li][p_idx]
                X = row
                if standardize_features:
                    X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-6)
                features_by_layer_prompt[li][p_idx] = X.astype(np.float32, copy=False)

        print(f"\n[Batch] Computing baseline perplexities...")
        baselines = []
        for prompt in prompts:
            base = evaluate_perplexity(
                model, tokenizer, [prompt], device, None, None,
                dtype=torch_dtype, max_length=max_length
            )
            baselines.append(base)

        layer_stats = {li: defaultdict(lambda: {"deltas": [], "ks": []}) for li in target_layers}
        per_layer_times = {}

        print(f"\n[Batch] Running clustering + evaluation per layer...")
        for li in target_layers:
            layer_timer_start = _tstamp()

            print(f"  Layer {li}: ", end="", flush=True)

            H_layer = features_by_layer_prompt[li][0].shape[0]
            max_k_eff = min(max_k, H_layer)

            clustering_results_li = defaultdict(dict)

            jobs = []

            for p_idx in range(len(prompts)):
                def _run_elbow(p_idx=p_idx):
                    Xp = features_by_layer_prompt[li][p_idx]
                    k_elbow = cluster_elbow(Xp, max_k_eff)
                    return ("elbow", p_idx, (k_elbow, None))
                jobs.append(_run_elbow)

            for p_idx in range(len(prompts)):
                def _run_silhouette(p_idx=p_idx):
                    Xp = features_by_layer_prompt[li][p_idx]
                    k_sil = cluster_silhouette(Xp, max_k_eff)
                    return ("silhouette", p_idx, (k_sil, None))
                jobs.append(_run_silhouette)

            for p_idx in range(len(prompts)):
                def _run_sim(p_idx=p_idx):
                    Xp = features_by_layer_prompt[li][p_idx]
                    k_sim, clusters_sim = cluster_similarity_threshold(Xp, sim_threshold)
                    return ("sim", p_idx, (k_sim, clusters_sim))
                jobs.append(_run_sim)

            print("clustering...", end="", flush=True)

            results = Parallel(n_jobs=8, prefer="threads")(
                delayed(fn)() for fn in jobs
            )

            for method_name, p_idx, value in results:
                clustering_results_li[method_name][p_idx] = value

            print(" eval...", end="", flush=True)

            methods = ["sim", "elbow", "silhouette"]

            for method in methods:
                deltas_for_method = []
                ks_for_method = []

                for p_idx, prompt in enumerate(prompts):
                    k_val, clusters_val = clustering_results_li[method][p_idx]

                    if clusters_val is None:
                        Xp = features_by_layer_prompt[li][p_idx]
                        clusters_val = compute_clusters(Xp, k_val)

                    ppl = evaluate_perplexity(
                        model, tokenizer, [prompt], device, li, clusters_val,
                        dtype=torch_dtype, max_length=max_length
                    )
                    delta = ppl - baselines[p_idx]

                    deltas_for_method.append(delta)
                    ks_for_method.append(k_val)

                layer_stats[li][method]["deltas"].extend(deltas_for_method)
                layer_stats[li][method]["ks"].extend(ks_for_method)

                print(f" {method}:avgΔ={np.mean(deltas_for_method):.3f}", end="", flush=True)

            layer_timer_end = _tstamp()
            per_layer_times[li] = layer_timer_end - layer_timer_start
            print(f"  [timer] {per_layer_times[li]:.3f}s", flush=True)

        print("\n[DynamicHeads] Final choices per layer (category-scoped tiebreaker):")
        for li in target_layers:
            best = _agg_best_method_tiebreaker(layer_stats[li], n_heads, delta_tolerance=0.5)

            best_for_print = {"median_k": n_heads}
            clusters = [[h] for h in range(n_heads)]
            method_ks = {}

            if best is not None:
                L_eff = attn_window if (attn_window is not None and attn_window > 0) else 256
                X_rep = _represent_heads_for_layer(
                    attn_by_layer[li], L_eff, standardize_features=standardize_features
                )
                clusters = _clusters_from_choice(X_rep, best, sim_threshold, n_heads)
                method_ks = _k_summary_for_layer(layer_stats[li])
                best_for_print = best

            _print_layer_decision(
                li=li,
                best_choice=best_for_print,
                method_ks=method_ks,
                clusters=clusters,
                print_mode="none"
            )

        _save_best_config_for_category(
            cat_name=cat,
            save_root="online_estimates",
            n_layers=n_layers,
            n_heads=n_heads,
            target_layers_evaluated=target_layers,
            attn_by_layer=attn_by_layer,
            layer_stats=layer_stats,
            sim_threshold=sim_threshold,
            attn_window=attn_window,
            standardize_features=standardize_features,
        )

        last_attn_by_layer_for_safest = attn_by_layer

        for li in target_layers:
            for method in layer_stats[li]:
                overall_layer_stats[li][method]["deltas"].extend(layer_stats[li][method]["deltas"])
                overall_layer_stats[li][method]["ks"].extend(layer_stats[li][method]["ks"])

        cat_timer_end = _tstamp()
        cat_elapsed = cat_timer_end - cat_timer_start

        print("\n[timer] Category timing summary:")
        print(f"  Category '{cat}' total time: {cat_elapsed:.3f}s")
        for li in target_layers:
            li_time = per_layer_times.get(li, None)
            if li_time is not None:
                print(f"    Layer {li}: {li_time:.3f}s")
        print()

    print("\n" + "=" * 100)
    print("Overall summary across all categories - Lowest Delta:")
    print("=" * 100)
    for li in target_layers:
        best = _agg_best_method_lowest_delta(overall_layer_stats[li], n_heads)
        if best is None:
            continue
        print(
            f"Layer {li:>2}:  best={best['method']:<11}  "
            f"K_mean={best['mean_k']:<2} (K_med={best['median_k']:<2})  "
            f"comp={best['comp']:>5.2f}  Δ_mean={best['mean_delta']:+.3f} ± {best['se_delta']:.3f} "
            f"(SE, n={best['n']})"
        )

    print("\n" + "=" * 100)
    print("Overall summary across all categories - Tiebreaker:")
    print("=" * 100)
    for li in target_layers:
        best = _agg_best_method_tiebreaker(overall_layer_stats[li], n_heads, delta_tolerance=0.5)
        if best is None:
            continue
        print(
            f"Layer {li:>2}:  best={best['method']:<11}  "
            f"K_mean={best['mean_k']:<2} (K_med={best['median_k']:<2})  "
            f"comp={best['comp']:>5.2f}  Δ_mean={best['mean_delta']:+.3f} ± {best['se_delta']:.3f} "
            f"(SE, n={best['n']})"
        )

    _save_safest_overall_config(
        save_root="online_estimates",
        n_layers=n_layers,
        n_heads=n_heads,
        overall_layer_stats=overall_layer_stats,
        last_attn_by_layer=last_attn_by_layer_for_safest,
        sim_threshold=sim_threshold,
        attn_window=attn_window,
        standardize_features=standardize_features,
    )


def _compact_rows(X: np.ndarray) -> Tuple[np.ndarray, float]:
    H, T = X.shape
    if T <= H:
        return X, 1e-4
    C = X.astype(np.float64)
    C -= C.mean(axis=0, keepdims=True)
    w, v = np.linalg.eigh(C @ C.T)
    return (v * np.sqrt(np.clip(w, 0.0, None))).astype(np.float32), 1e-4 * H / T


def _kmeans_inertia(X, k, rs=42, n_init=3, max_iter=300, tol=1e-4):
    if k == 1:
        mu = X.mean(axis=0, keepdims=True)
        D = X - mu
        return float(np.sum(D * D))
    return float(KMeans(
        n_clusters=int(k), random_state=rs, n_init=int(n_init), max_iter=int(max_iter),
        algorithm="elkan", copy_x=False, tol=tol
    ).fit(X).inertia_)


def _n_unique_rows(X: np.ndarray, atol: float = 1e-6) -> int:
    if X.shape[0] <= 1:
        return X.shape[0]
    Xr = np.round(X / atol).astype(np.int64)
    return int(np.unique(Xr, axis=0).shape[0])


def cluster_elbow(scores, max_k: int, percentile: int = 85) -> int:
    X = _ascontig32(scores)
    n_unique = _n_unique_rows(X)
    if n_unique <= 1:
        return 1
    eff_max_k = min(max_k, n_unique)

    X, tol = _compact_rows(X)
    total_var = _kmeans_inertia(X, 1)
    if total_var <= 0:
        return 1
    for k in range(1, eff_max_k + 1):
        v = total_var if k == 1 else _kmeans_inertia(X, k, rs=42, n_init=10, max_iter=300, tol=tol)
        if (total_var - v) / total_var * 100.0 >= float(percentile):
            return k
    return eff_max_k


def cluster_silhouette(
    scores: np.ndarray,
    max_k: int,
    threshold: float = 0.85,
    metric: str = "euclidean",
) -> int:
    X = np.asarray(scores, dtype=np.float32)
    n_samples = X.shape[0]
    n_unique = _n_unique_rows(X)
    if n_unique <= 1:
        return 1
    upper_k = max(2, min(max_k, n_samples - 1, n_unique))
    X, tol = _compact_rows(X) if metric == "euclidean" else (X, 1e-4)

    vals: list[tuple[int, float]] = []
    best_s = -1.0

    for k in range(2, upper_k + 1):
        labels = KMeans(n_clusters=k, random_state=42, n_init=3, max_iter=300, tol=tol).fit_predict(X)
        if np.unique(labels).size < 2 or np.unique(labels).size >= n_samples:
            continue
        try:
            s = silhouette_score(X, labels, metric=metric)
        except Exception:
            continue
        vals.append((k, s))
        if s > best_s:
            best_s = s

    if not vals:
        return upper_k

    max_s = max(s for _, s in vals)
    thr = max_s * threshold
    valid = [k for k, s in vals if s >= thr]
    return max(valid) if valid else vals[-1][0]


def cluster_similarity_threshold(scores, threshold: float) -> Tuple[int, List[List[int]]]:
    X = _as_float32_np(scores)
    H = X.shape[0]
    if H <= 1:
        return H, [[i] for i in range(H)]

    S = 1.0 - squareform(pdist(X, metric="cosine")).astype(np.float32, copy=False)

    M = np.eye(H, dtype=bool)
    sizes = M.sum(axis=1).astype(np.int32)
    tau = float(threshold)

    while True:
        sum_mat = M @ S @ M.T
        denom = (sizes[:, None] * sizes[None, :]).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_mat = sum_mat / denom
        mean_mat[np.tril_indices_from(mean_mat)] = -np.inf
        ij = np.unravel_index(np.argmax(mean_mat), mean_mat.shape)
        best = mean_mat[ij]
        if not np.isfinite(best) or best < tau:
            break
        i, j = int(ij[0]), int(ij[1])
        M[i, :] |= M[j, :]
        M = np.delete(M, j, axis=0)
        sizes[i] += sizes[j]
        sizes = np.delete(sizes, j, axis=0)

    clusters = [list(np.flatnonzero(M[r])) for r in range(M.shape[0])]
    return len(clusters), clusters


class DegenerateFeatures(RuntimeError):
    pass


def compute_clusters(scores, k: int, blocks: int = 1,
                     strict: bool = True) -> List[List[int]]:
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering, KMeans

    X = _as_float32_np(scores)
    H = int(X.shape[0])
    K = int(max(1, min(int(k), H)))

    blocks = int(max(1, blocks))
    if blocks > 1:
        if H % blocks:
            raise ValueError(
                f"compute_clusters: H={H} rows is not divisible by blocks={blocks}")
        per = H // blocks
        base, rem = divmod(K, blocks)
        out = []
        for b in range(blocks):
            kb = base + (1 if b < rem else 0)
            kb = int(min(max(1, kb), per))
            sub = compute_clusters(X[b * per:(b + 1) * per], kb, blocks=1,
                                   strict=strict)
            out.extend([[h + b * per for h in c] for c in sub])
        return out

    if K == 1:
        return [list(range(H))]
    if H <= 1:
        return [[i] for i in range(H)]

    norms = np.linalg.norm(X, axis=1, keepdims=True).astype(np.float32)
    Xn = np.zeros_like(X, dtype=np.float32)
    np.divide(X, np.clip(norms, 1e-12, None), out=Xn, where=(norms > 0))

    S = Xn @ Xn.T
    np.clip(S, -1.0, 1.0, out=S)

    D = 1.0 - S
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    if not np.isfinite(D).all():
        D = np.nan_to_num(D, nan=1.0, posinf=1.0, neginf=1.0)
        D = 0.5 * (D + D.T)
        np.fill_diagonal(D, 0.0)

    if np.allclose(D, 0.0) or (D.max() - D.min()) < 1e-12:
        if strict:
            raise DegenerateFeatures(
                f"[compute_clusters] all {H} head feature rows are "
                f"indistinguishable (pairwise distance range < 1e-12), so no "
                f"partition into {K} is supported by the data. Refusing to "
                f"return an arbitrary round-robin split. Pass strict=False to "
                f"accept one anyway.")
        print(f"[compute_clusters][WARN] degenerate feature matrix; falling "
              f"back to a round-robin split of {H} heads into {K}", flush=True)
        labels = np.arange(H) % K
    else:
        try:
            try:
                agg = AgglomerativeClustering(n_clusters=K, linkage="average", metric="precomputed")
            except TypeError:
                agg = AgglomerativeClustering(n_clusters=K, linkage="average", affinity="precomputed")
            labels = agg.fit_predict(D)
        except Exception:
            try:
                J = np.eye(H, dtype=np.float32) - (1.0 / H)
                D2 = np.maximum(D, 0.0) ** 2
                B = -0.5 * (J @ D2 @ J)

                w, V = np.linalg.eigh(B)
                idx = np.argsort(w)[::-1]
                d = int(min(max(2, K), min(32, H - 1)))
                w_sel = np.maximum(w[idx[:d]], 0.0)
                Xemb = V[:, idx[:d]] * np.sqrt(w_sel + 1e-12)

                km = KMeans(n_clusters=K, n_init=10, random_state=42, max_iter=300)
                labels = km.fit_predict(Xemb.astype(np.float32, copy=False))
            except Exception as e:
                if strict:
                    raise DegenerateFeatures(
                        f"[compute_clusters] neither agglomerative clustering "
                        f"nor the MDS+KMeans fallback could partition {H} heads "
                        f"into {K}: {type(e).__name__}: {e}. Refusing to return "
                        f"an arbitrary round-robin split.")
                print(f"[compute_clusters][WARN] both clusterers failed "
                      f"({type(e).__name__}); round-robin split", flush=True)
                labels = np.arange(H) % K

    clusters = [[] for _ in range(K)]
    for h, lab in enumerate(labels):
        clusters[int(lab) % K].append(int(h))
    clusters = [c for c in clusters if c]

    if len(clusters) < K:
        print(f"[compute_clusters][WARN] clusterer produced {len(clusters)} "
              f"non-empty clusters for K={K}; re-dealing {H} heads evenly",
              flush=True)
        heads = [h for c in clusters for h in c]
        clusters = [heads[i::K] for i in range(K)]
        clusters = [c for c in clusters if c]

    return clusters


def _weight_merge_is_exact(attn_module) -> bool:
    return (getattr(attn_module, "k_norm", None) is None
            and getattr(attn_module.k_proj, "bias", None) is None
            and getattr(attn_module.v_proj, "bias", None) is None)


def evaluate_perplexity(
    model, tokenizer, prompts, device, layer_idx, clusters,
    dtype: Optional[torch.dtype] = None, max_length: Optional[int] = None
) -> float:
    _dprint(f"[debug/batch] ppl_eval: prompts={len(prompts)} "
            f"mode={'sequential' if len(prompts)==1 else 'batched'}")
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    snap = None

    cfg = getattr(model, "config", None)

    attn_module = None
    merged = nullcontext()
    try:
        if layer_idx is not None and clusters is not None:
            attn_blocks = _utils_get_attention_modules(model)
            if layer_idx < 0 or layer_idx >= len(attn_blocks):
                raise IndexError(f"Layer index {layer_idx} out of range for {len(attn_blocks)} attention blocks.")
            attn_module = attn_blocks[layer_idx]

            if _weight_merge_is_exact(attn_module):
                snap = _snapshot_attn(attn_module)
                _merge_heads_in_attn(attn_module, cfg, clusters)
            else:
                from .acceptance import MergeSimulator
                merged = MergeSimulator(model, {layer_idx: clusters}).applied()

        with merged, torch.inference_mode():
            autocast_dtype = dtype or getattr(model, "dtype", torch.float16)
            for prompt in prompts:
                enc = _encode_cached(tokenizer, prompt, device, max_length=max_length)
                labels = enc["input_ids"].clone()
                if "attention_mask" in enc:
                    labels[enc["attention_mask"] == 0] = -100

                with torch.amp.autocast(device_type="cuda", dtype=autocast_dtype):
                    out = model(**enc, labels=labels, output_attentions=False, use_cache=False)

                valid_tokens = int(enc["attention_mask"].sum().item()) if "attention_mask" in enc else enc["input_ids"].size(1)
                total_loss += float(out.loss.item()) * valid_tokens
                total_tokens += valid_tokens

    finally:
        if snap is not None and attn_module is not None:
            _restore_attn(attn_module, snap)
            torch.cuda.empty_cache()

    return float(np.exp(total_loss / max(total_tokens, 1)))

def collect_attention_scores_batch(
    model,
    tokenizer,
    prompts,
    device,
    target_layers,
    max_length=None,
    batch_size=8,
    window_tokens=5,
    use_tail=False,
):
    import math

    model.eval()
    SAFE = 4096
    if max_length is None or max_length > SAFE:
        max_length = SAFE
        print(f"[Attention Safety] Capping at {SAFE} tokens")

    cfg = model.config
    H_q  = _utils_get_config_value(cfg, "num_attention_heads")
    H_kv = _utils_get_config_value(
        cfg, "num_key_value_heads",
        _utils_get_config_value(
            cfg, "num_kv_heads",
            _utils_get_config_value(
                cfg, "n_kv_heads",
                (_utils_get_config_value(cfg, "multi_query_group_num", H_q)
                 if _utils_get_config_value(cfg, "multi_query_attention", False)
                 else H_q)
            )
        )
    )
    hidden = _utils_get_config_value(cfg, "hidden_size")
    head_dim = _utils_get_config_value(cfg, "head_dim", None)
    if head_dim is None:
        head_dim = hidden // H_q
    groups = H_q // H_kv

    def _find_text_layers(m):
        for path in (
            "model.language_model.model.layers",
            "model.language_model.layers",
            "language_model.model.layers",
            "model.layers",
            "transformer.h",
            "transformer.encoder.layers",
        ):
            obj = m
            for p in path.split("."):
                obj = getattr(obj, p, None)
                if obj is None:
                    break
            if obj is None or len(obj) == 0:
                continue
            first = obj[0]
            attn = getattr(first, "self_attn", None) or getattr(first, "self_attention", None)
            if attn is None:
                continue
            cls_name = type(attn).__name__

            if "Gemma3" in cls_name:
                return [layer.self_attn for layer in obj], "gemma3_like"

            if hasattr(attn, "query_key_value") and hasattr(attn, "multi_query_attention"):
                return [layer.self_attention for layer in obj], "glm_like"

            if hasattr(attn, "query_key_value"):
                return [layer.self_attention for layer in obj], "falcon_like"

            if hasattr(attn, "qkv_proj") and hasattr(attn, "o_proj") \
                    and not hasattr(attn, "q_norm"):
                return [layer.self_attn for layer in obj], "qwen2_like"

            if hasattr(attn, "q_proj") and hasattr(attn, "k_proj"):
                return [layer.self_attn for layer in obj], "llama_like"

        raise RuntimeError("Could not find text attention layers")

    attn_blocks, kind = _find_text_layers(model)
    print(f"[collect_attention_scores_batch] Detected attention kind: {kind} "
          f"(H_q={H_q}, H_kv={H_kv}, groups={groups}, head_dim={head_dim})")

    results = {li: [None] * len(prompts) for li in target_layers}
    captured = {}
    handles = []

    if kind in ("llama_like", "gemma3_like"):
        def _make_hook(li, key, n_heads, blk):
            def hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                B, T, _ = t.shape
                t = t.view(B, T, n_heads, head_dim)
                norm_layer = getattr(blk, f"{key}_norm", None)
                if norm_layer is not None:
                    t = norm_layer(t)
                captured.setdefault(li, {})[key] = t.transpose(1, 2)
            return hook

        for li in target_layers:
            blk = attn_blocks[li]
            handles.append(blk.q_proj.register_forward_hook(_make_hook(li, "q", H_q, blk)))
            handles.append(blk.k_proj.register_forward_hook(_make_hook(li, "k", H_kv, blk)))

    elif kind in ("qwen2_like", "glm_like"):
        def _make_qkv_hook(li):
            def hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                B, T, _ = t.shape
                q_size = H_q * head_dim
                kv_size = H_kv * head_dim
                q = t[..., :q_size].view(B, T, H_q, head_dim).transpose(1, 2)
                k = t[..., q_size:q_size + kv_size].view(B, T, H_kv, head_dim).transpose(1, 2)
                captured.setdefault(li, {})["q"] = q
                captured.setdefault(li, {})["k"] = k
            return hook

        for li in target_layers:
            blk = attn_blocks[li]
            qkv_mod = (getattr(blk, "qkv_proj", None)
                       or getattr(blk, "query_key_value", None))
            if qkv_mod is None:
                raise RuntimeError(
                    f"[collect] {kind} layer {li} has neither qkv_proj nor "
                    f"query_key_value")
            handles.append(qkv_mod.register_forward_hook(_make_qkv_hook(li)))

    else:
        expected_fused = H_kv * (groups + 2) * head_dim
        print(f"[Falcon] Expecting fused QKV dim = {expected_fused}")

        def _make_qkv_hook(li):
            def hook(_mod, _inp, out):
                t = out[0] if isinstance(out, tuple) else out
                B, T, D = t.shape
                if D != expected_fused:
                    raise RuntimeError(
                        f"[Falcon] Layer {li}: fused QKV dim {D} != expected {expected_fused}"
                    )
                qkv = t.view(B, T, H_kv, groups + 2, head_dim)
                q = qkv[:, :, :, :groups, :].reshape(B, T, H_kv * groups, head_dim).transpose(1, 2)
                k = qkv[:, :, :, groups, :].transpose(1, 2)
                captured.setdefault(li, {})["q"] = q
                captured.setdefault(li, {})["k"] = k
            return hook

        for li in target_layers:
            blk = attn_blocks[li]
            qkv_mod = getattr(blk, "query_key_value", None)
            if qkv_mod is None:
                raise RuntimeError(f"[collect] Falcon layer {li} has no query_key_value")
            handles.append(qkv_mod.register_forward_hook(_make_qkv_hook(li)))

    _old_padding_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "right"
    try:
        encoded = []
        for p in prompts:
            enc = _encode_cached(tokenizer, p, device, max_length=max_length)
            S = int(enc["attention_mask"].sum().item()) if "attention_mask" in enc else int(enc["input_ids"].size(1))
            encoded.append((p, enc, S))

        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start:start + batch_size]
            texts = [p for p, _, _ in chunk]

            enc_batch = tokenizer(
                texts, return_tensors="pt", padding=True,
                truncation=(max_length is not None), max_length=max_length,
            ).to(device)

            captured.clear()
            with torch.inference_mode():
                _ = model(**enc_batch, output_attentions=False, use_cache=False)

            for b_idx, (_, _, true_len) in enumerate(chunk):
                if window_tokens in (None, 0):
                    Suse, i0 = true_len, 0
                else:
                    Suse = min(true_len, int(window_tokens))
                    i0 = true_len - Suse if use_tail else 0

                for li in target_layers:
                    if li not in captured or "q" not in captured[li] or "k" not in captured[li]:
                        raise RuntimeError(
                            f"[collect] Layer {li}: hooks did not capture Q/K. "
                            f"Layer not on forward path? captured keys: {list(captured.keys())[:5]}"
                        )
                    Q = captured[li]["q"][b_idx, :, :true_len, :].float()
                    K = captured[li]["k"][b_idx, :, :true_len, :].float()
                    if groups > 1:
                        K = K.repeat_interleave(groups, dim=0)
                    scores = torch.matmul(Q, K.transpose(-1, -2)) / math.sqrt(head_dim)
                    mask = torch.triu(
                        torch.ones(true_len, true_len, device=scores.device, dtype=torch.bool),
                        diagonal=1,
                    )
                    scores = scores.masked_fill(mask, float("-inf"))
                    probs = torch.softmax(scores, dim=-1)
                    block = probs[:, i0:i0 + Suse, i0:i0 + Suse]
                    feat = block.reshape(block.shape[0], -1).cpu().numpy().astype(np.float32, copy=False)
                    results[li][start + b_idx] = feat

            del enc_batch
            torch.cuda.empty_cache()
    finally:
        tokenizer.padding_side = _old_padding_side
        for h in handles:
            h.remove()

    return results

def collect_attention_scores_postrope(model, tokenizer, prompts, device,
                                      target_layers, max_length=None,
                                      window_tokens=5, use_tail=False):
    from .capture import _Capture
    from .utils import get_transformer_layers

    layers = get_transformer_layers(model)
    attn_mods = {}
    for li in target_layers:
        blk = layers[li]
        a = (getattr(blk, "self_attn", None)
             or getattr(blk, "self_attention", None)
             or getattr(blk, "attn", None))
        if a is None:
            raise RuntimeError(f"[collect/postrope] layer {li}: no attention "
                               f"submodule")
        attn_mods[li] = a

    results = {li: {} for li in target_layers}
    cap = _Capture(attn_mods)
    model.eval()
    with cap:
        for p_idx, text in enumerate(prompts):
            cap.by_layer.clear()
            enc = _encode_cached(tokenizer, text, device, max_length=max_length)
            with torch.inference_mode():
                model(**enc, use_cache=False)
            for li in target_layers:
                if li not in cap.by_layer:
                    raise RuntimeError(
                        f"[collect/postrope] layer {li} never ran; the model "
                        f"must be loaded with attn_implementation='eager'.")
                q, k, v, scaling = cap.by_layer[li]
                S = int(q.shape[1])
                groups = max(1, int(q.shape[0]) // int(k.shape[0]))
                ke = k.repeat_interleave(groups, dim=0) if groups > 1 else k
                scores = torch.matmul(q, ke.transpose(-1, -2)) * scaling
                mask = torch.triu(torch.ones(S, S, device=q.device,
                                             dtype=torch.bool), 1)
                probs = torch.softmax(scores.masked_fill(mask, float("-inf")),
                                      dim=-1)
                if window_tokens in (None, 0):
                    i0, use = 0, S
                else:
                    use = min(S, int(window_tokens))
                    i0 = S - use if use_tail else 0
                blk = probs[:, i0:i0 + use, i0:i0 + use]
                results[li][p_idx] = (blk.reshape(blk.shape[0], -1)
                                      .float().cpu().numpy()
                                      .astype(np.float32, copy=False))
            torch.cuda.empty_cache()
    return results


def _encode(tokenizer, text, device, max_length=None):
    kw = dict(return_tensors="pt")
    if max_length is not None:
        kw.update(dict(truncation=True, max_length=max_length))
    return tokenizer(text, **kw).to(device)

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _write_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)

def _pad_or_clip_rows(rows_list: List[np.ndarray], target_len: int) -> List[np.ndarray]:
    out = []
    for row in rows_list:
        row = _as_float32_np(row)
        H, Si = row.shape
        if Si >= target_len:
            out.append(row[:, -target_len:])
        else:
            pad = np.zeros((H, target_len - Si), dtype=np.float32)
            out.append(np.concatenate([pad, row], axis=1))
    return out


def _represent_heads_for_layer(attn_rows_per_prompt: List[np.ndarray],
                               target_len: int,
                               standardize_features: bool = True) -> np.ndarray:
    if not attn_rows_per_prompt:
        raise ValueError("No attention rows to represent.")
    aligned = _pad_or_clip_rows(attn_rows_per_prompt, target_len)
    X = np.mean(np.stack(aligned, axis=0), axis=0)
    if standardize_features:
        X = (X - X.mean(axis=1, keepdims=True)) / (X.std(axis=1, keepdims=True) + 1e-6)
    return X

def _clusters_from_choice(X: np.ndarray,
                          choice: dict | None,
                          sim_threshold: float,
                          fallback_heads: int,
                          k_cap: int | None = None) -> List[List[int]]:
    if choice is None:
        k = min(fallback_heads, k_cap) if k_cap is not None else fallback_heads
        return compute_clusters(X, max(1, int(k)))

    k = int(choice.get("median_k", choice.get("mean_k", fallback_heads)))
    k = max(1, min(k, fallback_heads))
    if k_cap is not None:
        k = min(k, int(k_cap))
    return compute_clusters(X, k)



def _save_best_config_for_category(
    cat_name: str,
    save_root: str,
    n_layers: int,
    n_heads: int,
    target_layers_evaluated: List[int],
    attn_by_layer: Dict[int, List[np.ndarray]],
    layer_stats: Dict[int, dict],
    sim_threshold: float,
    attn_window: int | None,
    standardize_features: bool = True,
):
    out_dir = os.path.join("online_estimates", f"{cat_name}_llama_best_config")
    _ensure_dir(out_dir)

    L = attn_window if (attn_window is not None and attn_window > 0) else 256

    evaluated_set = set(target_layers_evaluated)

    per_layer_k: List[int] = [n_heads for _ in range(n_layers)]

    for li in range(n_layers):
        if li in evaluated_set:
            best = _agg_best_method_tiebreaker(layer_stats[li], n_heads, delta_tolerance=0.5)
            X = _represent_heads_for_layer(attn_by_layer[li], L, standardize_features=standardize_features)
            clusters = _clusters_from_choice(X, best, sim_threshold, n_heads)
        else:
            clusters = [[h] for h in range(n_heads)]

        _write_json(os.path.join(out_dir, f"layer_{li}_out_cluster.json"), clusters)

        per_layer_k[li] = int(len(clusters))

    _write_json(os.path.join(out_dir, "per_layer_k.json"), per_layer_k)


def _save_safest_overall_config(
    save_root: str,
    n_layers: int,
    n_heads: int,
    overall_layer_stats: Dict[int, dict],
    last_attn_by_layer: Dict[int, List[np.ndarray]] | None,
    sim_threshold: float,
    attn_window: int | None,
    standardize_features: bool = True,
):
    out_dir = os.path.join(save_root, "safest_llama_best_config")
    _ensure_dir(out_dir)
    L = attn_window if (attn_window is not None and attn_window > 0) else 256

    per_layer_k: List[int] = [n_heads for _ in range(n_layers)]

    for li in range(n_layers):
        if li not in overall_layer_stats or not overall_layer_stats[li]:
            clusters = [[h] for h in range(n_heads)]
        else:
            best = _agg_best_method_tiebreaker(overall_layer_stats[li], n_heads, delta_tolerance=0.5)

            if last_attn_by_layer is not None and li in last_attn_by_layer and last_attn_by_layer[li]:
                X = _represent_heads_for_layer(last_attn_by_layer[li], L, standardize_features=standardize_features)
                clusters = _clusters_from_choice(X, best, sim_threshold, n_heads)
            else:
                clusters = [[h] for h in range(n_heads)]

        _write_json(os.path.join(out_dir, f"layer_{li}_out_cluster.json"), clusters)
        per_layer_k[li] = int(len(clusters))

    _write_json(os.path.join(out_dir, "per_layer_k.json"), per_layer_k)


if __name__ == "__main__":
    import argparse
    import os
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser(description="Online head clustering with per-category aggregation.")
    ap.add_argument("--model-id", default="meta-llama/Llama-2-7b-hf")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--max-k", type=int, default=16)
    ap.add_argument("--sim-threshold", type=float, default=0.97)
    ap.add_argument("--layers", type=str, default="all",
                    help='Layer spec like: "all", "[0,31]", or "[0,5][8,12][18,31]" (inclusive).')
    ap.add_argument("--max-length", type=int, default=None,
                    help="If set, pad/truncate inputs to this length for BOTH attention-collect and PPL.")
    ap.add_argument("--prompts-file", type=str, default="prompts.json",
                    help="JSON file containing prompts organized by category")
    ap.add_argument("--test-cache-reduction", action="store_true",
                    help="Test actual cache memory reduction")

    args = ap.parse_args()

    from CRELAY.sparsity.head_merge.refit import check_served_plan
    check_served_plan(args.model_id)

    if args.test_cache_reduction:
        print("\n" + "="*80)
        print("TESTING KV CACHE MEMORY REDUCTION")
        print("="*80)

        dtype_map = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32
        }

        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        print("\n1. Loading original model...")
        model_original = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=dtype_map[args.dtype],
            device_map=args.device
        )

        mem_original = measure_model_cache_memory(model_original, tokenizer, device=args.device)
        print(f"Original model peak allocation: {mem_original['cache_memory_gb']:.3f} GB")

        del model_original
        torch.cuda.empty_cache()

        print("\n2. Loading model with head merging...")
        model_merged = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            torch_dtype=dtype_map[args.dtype],
            device_map=args.device
        )

        config_path = "online_estimates/safest_llama_best_config/per_layer_k.json"
        if os.path.exists(config_path):
            with open(config_path) as f:
                per_layer_k = json.load(f)

            per_layer_clusters = {}
            for i in range(len(per_layer_k)):
                cluster_file = f"online_estimates/safest_llama_best_config/layer_{i}_out_cluster.json"
                if os.path.exists(cluster_file):
                    with open(cluster_file) as f:
                        per_layer_clusters[i] = json.load(f)

            model_merged = install_hf_cache_reduction_hooks(model_merged, per_layer_k, per_layer_clusters)

            mem_merged = measure_model_cache_memory(model_merged, tokenizer, device=args.device)
            print(f"Merged model peak allocation: {mem_merged['cache_memory_gb']:.3f} GB")

            reduction_pct = 100 * (1 - mem_merged['cache_memory_gb'] / mem_original['cache_memory_gb'])
            print(f"\nPeak allocation reduction: {reduction_pct:.1f}%")

            print("\nPer-layer K values:")
            n_layers = len(per_layer_k)
            original_heads = model_merged.config.num_key_value_heads if hasattr(model_merged.config, 'num_key_value_heads') else model_merged.config.num_attention_heads
            for i in range(min(5, n_layers)):
                print(f"  Layer {i}: {per_layer_k[i]}/{original_heads} heads")
            if n_layers > 5:
                print(f"  ... ({n_layers - 5} more layers)")
        else:
            print("No head merge config found. Run main clustering first.")
    else:
        with open(args.prompts_file, 'r', encoding='utf-8') as f:
            prompts_by_cat = json.load(f)

        run_by_category(
            model_id=args.model_id,
            device=args.device,
            dtype=args.dtype,
            prompts_by_category=prompts_by_cat,
            max_k=args.max_k,
            sim_threshold=args.sim_threshold,
            layers_spec=args.layers,
            max_length=args.max_length,
        )