import os
import json
import gc
import torch
from typing import List, Dict, Any, Optional, Tuple
from CRELAY.sparsity.token_sparsity.token_sparsity_manager import TokenSparsityConfig

def run_evaluation_with_hm(
    model_id: str,
    task_name: str,
    limit: int,
    batch_size: int,
    per_layer_k: List[int] = None,
    cluster_dir: str = None,
    measure_memory: bool = True,
) -> dict:
    import torch
    import gc
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from lm_eval.evaluator import simple_evaluate
    from lm_eval.models.huggingface import HFLM

    print("=" * 80)
    print("PHASE: ACCURACY EVALUATION (HF backend)")
    print("=" * 80)
    print(f"[Eval-HF] Task: {task_name}")
    print(f"[Eval-HF] Model: {model_id}")
    print(f"[Eval-HF] Limit: {limit}, Batch size: {batch_size}")

    def _peak_mem_gb():
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / (1024 ** 3)
        return round(peak, 3)

    def _reset_mem():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

    print("[Eval-HF] Running baseline evaluation (no head-merge)...")

    lm_baseline = HFLM(
        pretrained=model_id,
        batch_size=batch_size,
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype="float16" if torch.cuda.is_available() else "float32",
    )

    baseline_memory_gb = None
    if measure_memory and torch.cuda.is_available():
        _reset_mem()

    try:
        results_baseline = simple_evaluate(
            model=lm_baseline,
            tasks=[task_name],
            num_fewshot=0,
            batch_size=batch_size,
            limit=limit,
            write_out=False,
            log_samples=False,
        )
        baseline_metrics = results_baseline.get("results", {}).get(task_name, {})
    except Exception as e:
        print("[Eval-HF] Error during baseline evaluation:", repr(e))
        baseline_metrics = {"error": str(e)}

    if measure_memory and torch.cuda.is_available():
        baseline_memory_gb = _peak_mem_gb()
        print(f"[Memory] Baseline peak allocated: {baseline_memory_gb:.3f} GB")

    del lm_baseline
    gc.collect()
    _reset_mem()

    if not (per_layer_k and cluster_dir):
        metrics_clean = {}
        for key, val in baseline_metrics.items():
            if key.endswith("_stderr"):
                continue
            if key in ["alias", "samples"]:
                continue
            if isinstance(val, (int, float)):
                metrics_clean[key] = val

        out = {
            "task": task_name,
            "limit": limit,
            "head_merge_applied": False,
            "metrics": metrics_clean,
        }

        if baseline_memory_gb is not None:
            out["baseline_memory_gb"] = baseline_memory_gb

        return out

    print("[HM] Loading model to apply KV-head reduction (Head-Merge)...")

    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        low_cpu_mem_usage=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("[HM] Applying KV head merge...")
    model = apply_hf_cache_reduction(
        model,
        per_layer_k=per_layer_k,
        cluster_dir=cluster_dir,
    )

    lm_merged = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        batch_size=batch_size,
        device="cuda" if torch.cuda.is_available() else "cpu",
        dtype="float16" if torch.cuda.is_available() else "float32",
    )

    merged_memory_gb = None
    if measure_memory and torch.cuda.is_available():
        _reset_mem()

    print("[Eval-HF] Running evaluation WITH head-merge...")
    try:
        results_merged = simple_evaluate(
            model=lm_merged,
            tasks=[task_name],
            num_fewshot=0,
            batch_size=batch_size,
            limit=limit,
            write_out=False,
            log_samples=False,
        )
        merged_metrics = results_merged.get("results", {}).get(task_name, {})
    except Exception as e:
        print("[Eval-HF] Error during head-merge evaluation:", repr(e))
        merged_metrics = {"error": str(e)}

    if measure_memory and torch.cuda.is_available():
        merged_memory_gb = _peak_mem_gb()
        print(f"[Memory] Head-merge peak allocated: {merged_memory_gb:.3f} GB")

    del lm_merged
    del model
    gc.collect()
    _reset_mem()

    def _clean_metrics(d):
        clean = {}
        for k, v in d.items():
            if k.endswith("_stderr"):
                continue
            if k in ["alias", "samples"]:
                continue
            if isinstance(v, (int, float)):
                clean[k] = v
        return clean

    baseline_clean = _clean_metrics(baseline_metrics)
    merged_clean = _clean_metrics(merged_metrics)

    out = {
        "task": task_name,
        "limit": limit,
        "head_merge_applied": True,
        "baseline_metrics": baseline_clean,
        "head_merge_metrics": merged_clean,
    }

    if baseline_memory_gb is not None and merged_memory_gb is not None:
        saved = baseline_memory_gb - merged_memory_gb
        saved_pct = (saved / baseline_memory_gb * 100.0) if baseline_memory_gb > 0 else 0.0
        out["memory_stats"] = {
            "baseline_gb": baseline_memory_gb,
            "head_merge_gb": merged_memory_gb,
            "saved_gb": round(saved, 3),
            "saved_pct": round(saved_pct, 1),
        }

    return out


def release_cuda():
    import gc
    import torch

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


def apply_hf_cache_reduction(model, per_layer_k, cluster_dir):
    import torch
    import torch.nn as nn
    import json
    import os
    
    attn_modules = []
    for name, module in model.named_modules():
        if hasattr(module, 'k_proj') and hasattr(module, 'v_proj'):
            attn_modules.append((name, module))
    
    total_original_params = 0
    total_reduced_params = 0
    
    for layer_idx, (name, module) in enumerate(attn_modules):
        if layer_idx >= len(per_layer_k):
            continue
            
        k_reduced = per_layer_k[layer_idx]
        
        cluster_file = os.path.join(cluster_dir, f"layer_{layer_idx}_out_cluster.json")
        if not os.path.exists(cluster_file):
            print(f"  [Warning] Cluster file not found: {cluster_file}")
            continue
            
        with open(cluster_file) as f:
            clusters = json.load(f)
        
        hidden_dim = module.k_proj.weight.shape[1]
        original_k_dim = module.k_proj.weight.shape[0]
        original_v_dim = module.v_proj.weight.shape[0]
        
        if hasattr(module, 'head_dim'):
            head_dim = module.head_dim
        elif hasattr(module, 'num_key_value_heads'):
            head_dim = original_k_dim // module.num_key_value_heads
        elif hasattr(module, 'num_attention_heads'):
            head_dim = original_k_dim // module.num_attention_heads
        else:
            head_dim = 128 if original_k_dim % 128 == 0 else 64
        
        num_heads = original_k_dim // head_dim
        
        if k_reduced >= num_heads:
            continue
            
        print(f"  Layer {layer_idx} ({name}): Reducing {num_heads} → {k_reduced} KV heads")
        
        k_merged_weights = []
        v_merged_weights = []
        k_merged_bias = [] if module.k_proj.bias is not None else None
        v_merged_bias = [] if module.v_proj.bias is not None else None
        
        for cluster_idx, cluster in enumerate(clusters[:k_reduced]):
            cluster_k_weights = []
            cluster_v_weights = []
            cluster_k_bias = [] if k_merged_bias is not None else None
            cluster_v_bias = [] if v_merged_bias is not None else None
            
            for h in cluster:
                h = h % num_heads
                start_idx = h * head_dim
                end_idx = (h + 1) * head_dim
                
                cluster_k_weights.append(module.k_proj.weight[start_idx:end_idx])
                cluster_v_weights.append(module.v_proj.weight[start_idx:end_idx])
                
                if cluster_k_bias is not None:
                    cluster_k_bias.append(module.k_proj.bias[start_idx:end_idx])
                if cluster_v_bias is not None:
                    cluster_v_bias.append(module.v_proj.bias[start_idx:end_idx])
            
            if cluster_k_weights:
                avg_k = torch.stack(cluster_k_weights).mean(dim=0)
                avg_v = torch.stack(cluster_v_weights).mean(dim=0)
                k_merged_weights.append(avg_k)
                v_merged_weights.append(avg_v)
                
                if cluster_k_bias is not None and cluster_k_bias:
                    k_merged_bias.append(torch.stack(cluster_k_bias).mean(dim=0))
                if cluster_v_bias is not None and cluster_v_bias:
                    v_merged_bias.append(torch.stack(cluster_v_bias).mean(dim=0))
        
        new_k_dim = k_reduced * head_dim
        new_v_dim = k_reduced * head_dim
        
        new_k_proj = nn.Linear(hidden_dim, new_k_dim, bias=module.k_proj.bias is not None)
        new_v_proj = nn.Linear(hidden_dim, new_v_dim, bias=module.v_proj.bias is not None)
        
        if k_merged_weights:
            new_k_proj.weight.data = torch.cat(k_merged_weights, dim=0)
            new_v_proj.weight.data = torch.cat(v_merged_weights, dim=0)
            
            if k_merged_bias:
                new_k_proj.bias.data = torch.cat(k_merged_bias, dim=0)
            if v_merged_bias:
                new_v_proj.bias.data = torch.cat(v_merged_bias, dim=0)
        
        new_k_proj = new_k_proj.to(module.k_proj.weight.device).to(module.k_proj.weight.dtype)
        new_v_proj = new_v_proj.to(module.v_proj.weight.device).to(module.v_proj.weight.dtype)
        
        module._original_num_kv_heads = getattr(module, 'num_key_value_heads', num_heads)
        
        module.k_proj = new_k_proj
        module.v_proj = new_v_proj
        
        if hasattr(module, 'num_key_value_heads'):
            module.num_key_value_heads = k_reduced
        
        total_original_params += original_k_dim * hidden_dim + original_v_dim * hidden_dim
        total_reduced_params += new_k_dim * hidden_dim + new_v_dim * hidden_dim
    
    if total_original_params > 0:
        reduction_pct = 100 * (1 - total_reduced_params / total_original_params)
        print(f"[Cache Reduction] KV parameters: {total_original_params:,} → {total_reduced_params:,} ({reduction_pct:.1f}% reduction)")
    
    return model

def run_memory_probe_json(
    model_id: str,
    requests: list[tuple[str, int, dict]],
    per_layer_k: Optional[list[int]],
    cluster_dir: Optional[str],
    max_prompts: int = 4,
    token_sparsity_config: Optional[TokenSparsityConfig] = None,
):
    import torch
    import gc
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

    if len(requests) == 0:
        return None
    if not torch.cuda.is_available():
        print("[MemoryProbe] No CUDA device; skipping the memory probe.")
        return None

    subset = requests[: max_prompts]

    def _current_mem_gb() -> Optional[float]:
        if not torch.cuda.is_available():
            return None
        torch.cuda.synchronize()
        return round(torch.cuda.memory_allocated() / (1024 ** 3), 3)

    def _peak_mem_gb() -> Optional[float]:
        if not torch.cuda.is_available():
            return None
        torch.cuda.synchronize()
        return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)

    def _reset_mem():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

    def _ctx_limit(cfg) -> int:
        for attr in [
            "max_position_embeddings",
            "max_seq_len",
            "max_sequence_length",
            "max_seq_length",
        ]:
            if hasattr(cfg, attr) and getattr(cfg, attr) is not None:
                return int(getattr(cfg, attr))
        return 4096

    def _calculate_kv_cache_size_gb(n_layers, n_kv_heads, head_dim, seq_len, dtype=torch.float16):
        bytes_per_element = torch.finfo(dtype).bits // 8
        kv_bytes = 2 * n_layers * n_kv_heads * head_dim * seq_len * bytes_per_element
        return kv_bytes / (1024 ** 3)

    @torch.no_grad()
    def _run_generate_loop(model, tokenizer):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.eval()

        max_seq_len = 0
        for instr, max_new, _slo in subset:
            enc = tokenizer(
                instr,
                return_tensors="pt",
                truncation=False,
            )
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)

            ctx_lim = _ctx_limit(model.config)
            usable_ctx = max(ctx_lim - int(max_new), 1)

            if input_ids.shape[1] > usable_ctx:
                input_ids = input_ids[:, -usable_ctx:]
                attn_mask = attn_mask[:, -usable_ctx:]

            prompt_len = input_ids.shape[1]
            
            outputs = model.generate(
                input_ids=input_ids,
                attention_mask=attn_mask,
                max_new_tokens=int(max_new),
                do_sample=False,
                num_beams=1,
            )
            
            total_seq_len = outputs.shape[1]
            max_seq_len = max(max_seq_len, total_seq_len)
        
        return max_seq_len

    cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    from CRELAY.sparsity.head_merge.utils import get_config_value
    n_layers = get_config_value(cfg, "num_hidden_layers")
    n_attention_heads = get_config_value(cfg, "num_attention_heads")
    hidden_size = get_config_value(cfg, "hidden_size")
    head_dim = int(get_config_value(cfg, "head_dim")
                   or (hidden_size // n_attention_heads))
    n_kv_heads_baseline = get_config_value(cfg, "num_key_value_heads",
                                           n_attention_heads)

    print(f"[MemoryProbe] Model architecture: {n_layers} layers, {n_kv_heads_baseline} KV heads, head_dim={head_dim}")

    print("[MemoryProbe] Loading baseline HF model for memory check...")
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    _reset_mem()
    baseline_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    baseline_model_size_gb = _current_mem_gb()
    print(f"[MemoryProbe] Baseline model size: {baseline_model_size_gb:.3f} GB")

    if torch.cuda.is_available():
        _reset_mem()
    
    actual_seq_len = 0
    try:
        actual_seq_len = _run_generate_loop(baseline_model, tokenizer)
        print(f"[MemoryProbe] Actual sequence length used: {actual_seq_len} tokens")
    except Exception as e:
        print(f"[MemoryProbe] Baseline generate error (non-fatal): {e}")
        actual_seq_len = max([len(tokenizer.encode(r[0])) + r[1] for r in subset])

    effective_seq_len = actual_seq_len
    if token_sparsity_config:
        effective_seq_len = int(actual_seq_len * token_sparsity_config.gpu_token_ratio)
        print(f"[TokenSparse] Effective sequence: {actual_seq_len} → {effective_seq_len} tokens")

    baseline_total_gb = _peak_mem_gb()
    measured_other_baseline_gb = baseline_total_gb - baseline_model_size_gb if baseline_total_gb else None
    
    kv_cache_baseline_theoretical_gb = _calculate_kv_cache_size_gb(
        n_layers=n_layers,
        n_kv_heads=n_kv_heads_baseline,
        head_dim=head_dim,
        seq_len=effective_seq_len,
        dtype=torch_dtype,
    )
    print(f"[MemoryProbe] Baseline total peak: {baseline_total_gb:.3f} GB (MEASURED)")
    print(f"[MemoryProbe] Baseline other memory: {measured_other_baseline_gb:.3f} GB (MEASURED: cache+acts+workspace)")
    print(f"[MemoryProbe]   └─ KV cache calculated: {kv_cache_baseline_theoretical_gb:.3f} GB (for reference)")

    del baseline_model
    gc.collect()
    _reset_mem()

    merged_model_size_gb = None
    merged_total_gb = None
    measured_other_hm_gb = None
    kv_cache_hm_theoretical_gb = None
    n_kv_heads_reduced = None
    
    if per_layer_k and cluster_dir:
        print("[MemoryProbe] Loading HF model + applying Head-Merge for memory check...")

        n_kv_heads_reduced = sum(per_layer_k) / len(per_layer_k)
        print(f"[MemoryProbe] Average reduced KV heads: {n_kv_heads_reduced:.2f}")

        _reset_mem()
        merged_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch_dtype,
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )

        merged_model = apply_hf_cache_reduction(
            merged_model,
            per_layer_k=per_layer_k,
            cluster_dir=cluster_dir,
        )

        merged_model_size_gb = _current_mem_gb()
        print(f"[MemoryProbe] Head-merge model size: {merged_model_size_gb:.3f} GB")

        if torch.cuda.is_available():
            _reset_mem()
        try:
            _run_generate_loop(merged_model, tokenizer)
        except Exception as e:
            print(f"[MemoryProbe] Head-merge generate error (expected-ish): {e}")

        merged_total_gb = _peak_mem_gb()
        measured_other_hm_gb = merged_total_gb - merged_model_size_gb if merged_total_gb else None
        
        kv_cache_hm_theoretical_gb = _calculate_kv_cache_size_gb(
            n_layers=n_layers,
            n_kv_heads=n_kv_heads_reduced,
            head_dim=head_dim,
            seq_len=effective_seq_len,
            dtype=torch_dtype,
        )
        print(f"[MemoryProbe] Head-merge total peak: {merged_total_gb:.3f} GB (MEASURED)")
        print(f"[MemoryProbe] Head-merge other memory: {measured_other_hm_gb:.3f} GB (MEASURED: cache+acts+workspace)")
        print(f"[MemoryProbe]   └─ KV cache calculated: {kv_cache_hm_theoretical_gb:.3f} GB (for reference)")
        del merged_model
        gc.collect()
        _reset_mem()

    mem_block = {
        "sequence_length": actual_seq_len,
        "effective_sequence_length": effective_seq_len,
        "token_sparsity_ratio": token_sparsity_config.gpu_token_ratio if token_sparsity_config else 1.0,
        
        "n_kv_heads_baseline": n_kv_heads_baseline,
        "head_dim": head_dim,
        "n_layers": n_layers,
        
        "model_baseline_gb": baseline_model_size_gb,
        
        "total_baseline_gb": baseline_total_gb,
        
        "other_baseline_gb": measured_other_baseline_gb,
        
        "kv_cache_calculated_gb": round(kv_cache_baseline_theoretical_gb, 3),
    }

    if merged_model_size_gb is not None:
        mem_block["n_kv_heads_reduced"] = n_kv_heads_reduced
        
        mem_block["model_hm_gb"] = merged_model_size_gb
        
        mem_block["total_hm_gb"] = merged_total_gb
        
        mem_block["other_hm_gb"] = measured_other_hm_gb
        
        mem_block["kv_cache_hm_calculated_gb"] = round(kv_cache_hm_theoretical_gb, 3)
        
        if measured_other_baseline_gb is not None and measured_other_hm_gb is not None:
            other_saved = measured_other_baseline_gb - measured_other_hm_gb
            mem_block["other_saved_gb"] = round(other_saved, 3)
            if measured_other_baseline_gb > 0:
                mem_block["other_saved_pct"] = round(
                    100.0 * other_saved / measured_other_baseline_gb, 1
                )
        
        if baseline_total_gb is not None and merged_total_gb is not None:
            total_saved = baseline_total_gb - merged_total_gb
            mem_block["total_saved_gb"] = round(total_saved, 3)
            if baseline_total_gb > 0:
                mem_block["total_saved_pct"] = round(
                    100.0 * total_saved / baseline_total_gb, 1
                )

    return {
        "head_merge_applied": bool(per_layer_k),
        "memory_stats": mem_block,
        "note": "memory_stats with theoretical KV cache and estimated activations",
    }


