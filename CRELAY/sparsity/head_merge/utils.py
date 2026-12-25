import os
import json
import numpy as np
import torch
from typing import Optional, Any, List, Tuple
import re


def get_config_value(cfg, key: str, default=None):
    if cfg is None:
        return default
    
    if hasattr(cfg, key):
        val = getattr(cfg, key)
        if val is not None:
            return val
    
    if hasattr(cfg, "text_config") and getattr(cfg, "text_config") is not None:
        sub = cfg.text_config
        if hasattr(sub, key):
            val = getattr(sub, key)
            if val is not None:
                return val
    
    return default


_FP16_UNSAFE_MODEL_TYPES = {"gemma", "gemma2", "gemma3", "gemma3_text"}


def resolve_calibration_dtype(cfg, requested=None, verbose: bool = True):
    model_type = str(get_config_value(cfg, "model_type", "") or "").lower()
    unsafe = model_type in _FP16_UNSAFE_MODEL_TYPES

    def _norm(d):
        if d is None:
            return None
        if isinstance(d, torch.dtype):
            return d
        return getattr(torch, str(d).replace("torch.", ""), None)

    if unsafe:
        chosen, why = torch.bfloat16, f"{model_type} overflows in float16"
    elif _norm(requested) is not None:
        chosen, why = _norm(requested), "requested"
    else:
        cfg_dtype = _norm(get_config_value(cfg, "torch_dtype", None)
                          or get_config_value(cfg, "dtype", None))
        if cfg_dtype in (torch.float16, torch.bfloat16):
            chosen, why = cfg_dtype, "checkpoint dtype"
        elif torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            chosen, why = torch.bfloat16, "default (bf16-capable GPU)"
        else:
            chosen, why = torch.float16, "default (no bf16 support)"

    if verbose:
        note = ""
        if unsafe and _norm(requested) not in (None, torch.bfloat16):
            note = f"  [OVERRIDE: {requested} would produce NaN features]"
        print(f"[HM-Config] Calibration dtype: {chosen} ({why}){note}")
    return chosen


def _checkpoint_file(model_id: str, name: str) -> Optional[str]:
    if os.path.isdir(model_id):
        path = os.path.join(model_id, name)
    else:
        try:
            from huggingface_hub import try_to_load_from_cache
            path = try_to_load_from_cache(model_id, name)
        except Exception:
            return None
    return path if isinstance(path, str) and os.path.isfile(path) else None


def _checkpoint_bytes(model_id: str) -> Optional[int]:
    idx = _checkpoint_file(model_id, "model.safetensors.index.json")
    if idx:
        try:
            with open(idx) as f:
                total = json.load(f).get("metadata", {}).get("total_size")
            if total:
                return int(total)
        except Exception:
            pass
        shard_dir = os.path.dirname(idx)
    else:
        single = _checkpoint_file(model_id, "model.safetensors")
        if not single:
            return None
        shard_dir = os.path.dirname(single)
    try:
        return sum(os.path.getsize(os.path.realpath(os.path.join(shard_dir, f)))
                   for f in os.listdir(shard_dir) if f.endswith(".safetensors"))
    except Exception:
        return None


def resolve_calibration_placement(model_id: str, device: str = "cuda:0",
                                  headroom: float = 0.85, verbose: bool = True):
    nbytes = _checkpoint_bytes(model_id)
    if not torch.cuda.is_available() or nbytes is None:
        if verbose and nbytes is None:
            print("[HM-Config] Placement: checkpoint size unknown, using single device")
        return {"needs_to_device": True}

    try:
        from transformers import AutoConfig
        qcfg = getattr(AutoConfig.from_pretrained(model_id, trust_remote_code=True),
                       "quantization_config", None)
    except Exception:
        qcfg = None
    if qcfg:
        method = str((qcfg.get("quant_method") if isinstance(qcfg, dict)
                      else getattr(qcfg, "quant_method", "")) or "").lower()
        bits = {"mxfp4": 4.25, "fp8": 8, "awq": 4, "gptq": 4}.get(method)
        if bits:
            inflated = int(nbytes * (16.0 / bits))
            if verbose:
                print(f"[HM-Config] Placement: checkpoint is {method}; "
                      f"{nbytes / (1 << 30):.1f} GiB on disk -> ~"
                      f"{inflated / (1 << 30):.1f} GiB once loaded in a float dtype")
            nbytes = inflated

    idx = 0
    if isinstance(device, str) and ":" in device:
        try:
            idx = int(device.split(":")[1])
        except Exception:
            idx = 0
    free, _total = torch.cuda.mem_get_info(idx)
    n_gpu = torch.cuda.device_count()
    gib = 1 << 30

    if nbytes <= free * headroom:
        if verbose:
            print(f"[HM-Config] Placement: {nbytes/gib:.1f} GiB weights fit on "
                  f"{device} ({free/gib:.1f} GiB free) -> single device")
        return {"needs_to_device": True}

    if n_gpu > 1:
        if verbose:
            print(f"[HM-Config] Placement: {nbytes/gib:.1f} GiB weights exceed "
                  f"{free/gib:.1f} GiB free on {device}; sharding across "
                  f"{n_gpu} GPUs via device_map='auto'")
        return {"device_map": "auto", "needs_to_device": False}

    if verbose:
        print(f"[HM-Config] WARNING: {nbytes/gib:.1f} GiB weights vs "
              f"{free/gib:.1f} GiB free on the only GPU; expect OOM. Consider "
              f"fewer calibration prompts or a shorter --max-length.")
    return {"needs_to_device": True}


def load_calibration_model(model_id: str, device: str = "cuda:0", attn: str = "sdpa"):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        device = "cpu"
    dtype = resolve_calibration_dtype(
        AutoConfig.from_pretrained(model_id, trust_remote_code=True))
    placement = resolve_calibration_placement(model_id, device=device)
    to_device = placement.pop("needs_to_device", True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=dtype, low_cpu_mem_usage=True,
        attn_implementation=attn, **placement)
    return (model.to(device) if to_device else model).eval(), tokenizer, dtype


def calibration_tokens(tokenizer, text_file: Optional[str] = None,
                       held_out: bool = False) -> List[int]:
    if text_file:
        with open(text_file, encoding="utf-8") as f:
            ids = tokenizer(f.read(), add_special_tokens=False,
                            verbose=False).input_ids
        cut = len(ids) - len(ids) // 10
        return ids[cut:] if held_out else ids[:cut]

    from datasets import load_dataset
    rows = load_dataset("wikitext", "wikitext-2-raw-v1",
                        split="validation" if held_out else "train")["text"]
    text = "\n".join(t for t in rows[:12000] if t.strip())
    return tokenizer(text, add_special_tokens=False, verbose=False).input_ids


def cut_passages(tokenizer, ids: List[int], n: int,
                 length: int = 1024) -> torch.Tensor:
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    take = length - len(bos)
    if len(ids) < take:
        raise ValueError(
            f"[Calibration] this part of the text has {len(ids)} tokens and one "
            f"passage needs {take}. Use a longer text; {10 * take} tokens are "
            f"enough for every part.")
    n = min(n, len(ids) // take)
    step = (len(ids) - take) // n
    return torch.tensor([bos + ids[i * step:i * step + take] for i in range(n)])


def resolve_model_architecture(model_or_config) -> Tuple[int, int, int]:
    if hasattr(model_or_config, "config"):
        cfg = model_or_config.config
        model = model_or_config
    else:
        cfg = model_or_config
        model = None
    
    H_q = get_config_value(cfg, "num_attention_heads")
    H_kv = get_config_value(cfg, "num_key_value_heads", H_q)
    n_layers = get_config_value(cfg, "num_hidden_layers")
    
    if n_layers is None and model is not None:
        n_layers = _count_layers_from_model(model)
    
    if H_q is None:
        raise ValueError("Could not determine num_attention_heads from config")
    if n_layers is None:
        raise ValueError("Could not determine num_hidden_layers from config")
    
    return int(H_q), int(H_kv) if H_kv is not None else int(H_q), int(n_layers)


def _count_layers_from_model(model) -> Optional[int]:
    for root_name, leaf_path in [
        ("model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("model", "decoder.layers"),
    ]:
        root = getattr(model, root_name, None)
        if root is None:
            continue
        
        obj = root
        ok = True
        for part in leaf_path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                ok = False
                break
        
        if ok and obj is not None:
            try:
                return len(obj)
            except Exception:
                pass
    
    cnt = 0
    for m in model.modules():
        if hasattr(m, "o_proj") and (hasattr(m, "qkv_proj") or hasattr(m, "q_proj")):
            cnt += 1
    
    return cnt if cnt > 0 else None


def get_attention_modules(model) -> List[Any]:
    layers = get_transformer_layers(model)
    if layers is not None:
        attns = [getattr(layer, "self_attn", None) for layer in layers]
        if attns and all(hasattr(a, "q_proj") and hasattr(a, "k_proj")
                         and hasattr(a, "v_proj") for a in attns):
            return attns

    attns = []
    for name, m in model.named_modules():
        if hasattr(m, "q_proj") and hasattr(m, "k_proj") and hasattr(m, "v_proj"):
            attns.append(m)
    
    if not attns:
        raise RuntimeError("Could not find any attention modules with q_proj/k_proj/v_proj")
    
    return attns


def get_transformer_layers(model):
    if hasattr(model, "language_model"):
        lm = getattr(model, "language_model", None)
        if lm is not None and hasattr(lm, "layers"):
            return lm.layers
    
    if hasattr(model, "model"):
        inner = getattr(model, "model", None)
        if inner is not None and hasattr(inner, "layers"):
            return inner.layers
    
    if hasattr(model, "transformer"):
        transformer = getattr(model, "transformer", None)
        if transformer is not None and hasattr(transformer, "h"):
            return transformer.h
    
    return None


def to_float32_numpy(x) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return np.ascontiguousarray(x.detach().float().cpu().numpy())
    
    arr = np.asarray(x)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32, copy=False)
    
    if not arr.flags['C_CONTIGUOUS']:
        arr = np.ascontiguousarray(arr)
    
    return arr


def to_contiguous_float32(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    if not X.flags['C_CONTIGUOUS']:
        X = np.ascontiguousarray(X)
    return X


def is_llama_like(model) -> bool:
    config = getattr(model, "config", None)
    if config is None:
        return False
    
    model_type = str(getattr(config, "model_type", "")).lower()
    class_name = model.__class__.__name__.lower()
    
    llama_like_types = ["llama", "gemma", "mistral", "qwen", "yi"]
    
    return (
        any(t in model_type for t in llama_like_types) or
        any(t in class_name for t in llama_like_types)
    )


def is_gqa_model(model_or_config) -> bool:
    H_q, H_kv, _ = resolve_model_architecture(model_or_config)
    return H_kv < H_q


def parse_layers_spec(layers_spec: Optional[str], n_layers: int) -> List[int]:
    if layers_spec is None or layers_spec.strip() == "":
        start = max(0, n_layers - 14)
        return list(range(start, n_layers))
    
    s = layers_spec.strip().lower()
    if s == "all":
        return list(range(n_layers))
    
    matches = re.findall(r'\[(\d+)(?:\s*,\s*(\d+))?\]', s)
    if not matches:
        raise ValueError(f"Invalid --layers spec: {layers_spec}")
    
    indices: List[int] = []
    for a, b in matches:
        i = int(a)
        if b is None or b == "":
            if 0 <= i < n_layers:
                indices.append(i)
            continue
        
        j = int(b)
        lo, hi = min(i, j), max(i, j)
        lo = max(0, lo)
        hi = min(n_layers - 1, hi)
        if lo <= hi:
            indices.extend(range(lo, hi + 1))
    
    if not indices:
        raise ValueError(f"--layers resolved to empty set: {layers_spec}")
    
    seen = set()
    unique = []
    for x in indices:
        if x not in seen:
            seen.add(x)
            unique.append(x)
    
    return unique


def derive_k_from_offline_dir(offline_dir: str, n_layers: int, default_k: int) -> List[int]:
    ks: List[int] = []
    for li in range(n_layers):
        path = os.path.join(offline_dir, f"layer_{li}_out_cluster.json")
        try:
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            clusters = obj.get("clusters") if isinstance(obj, dict) else obj
            if isinstance(clusters, list):
                ks.append(len(clusters))
            else:
                ks.append(default_k)
        except Exception:
            ks.append(default_k)
    return ks