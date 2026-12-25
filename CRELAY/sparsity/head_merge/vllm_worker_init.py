import os
import json
from pathlib import Path


def _safe_imports():
    mods = {}
    try:
        from vllm.model_executor.models.llama import LlamaAttention
        mods["LlamaAttention"] = LlamaAttention
    except Exception:
        pass
    try:
        from vllm.model_executor.models.falcon import FalconAttention
        mods["FalconAttention"] = FalconAttention
    except Exception:
        pass
    try:
        from vllm.model_executor.models.gemma3 import Gemma3Attention
        mods["Gemma3Attention"] = Gemma3Attention
    except Exception:
        pass
    try:
        from vllm.model_executor.models.qwen2 import Qwen2Attention
        mods["Qwen2Attention"] = Qwen2Attention
    except Exception:
        pass
    try:
        from vllm.model_executor.models.qwen3 import Qwen3Attention
        mods["Qwen3Attention"] = Qwen3Attention
    except Exception:
        pass
    try:
        from vllm.model_executor.models.chatglm import GLMAttention
        mods["GLMAttention"] = GLMAttention
    except Exception:
        pass
    try:
        from vllm.model_executor.models.glm4 import Glm4Attention
        mods["Glm4Attention"] = Glm4Attention
    except Exception:
        pass
    try:
        from vllm.model_executor.models.glm4_moe import Glm4MoeAttention
        mods["Glm4MoeAttention"] = Glm4MoeAttention
    except Exception:
        pass
    return mods


def install_token_sparsity_patch_if_enabled():
    print("[CRELAY][TS] Worker environment variables:")
    for key, value in os.environ.items():
        if key.startswith("CRELAY"):
            print(f"  {key}={value}")

    strategy = os.getenv("CRELAY_TOKEN_STRATEGY", "")
    ratio = os.getenv("CRELAY_TOKEN_SPARSITY_RATIO")

    is_h2o = strategy.lower() == "h2o_heavy_hitter"
    is_ratio = False
    if ratio is not None:
        try:
            is_ratio = 0.0 < float(ratio) < 1.0
        except ValueError:
            pass

    print(f"[CRELAY][TS] Enable check - H2O: {is_h2o}, Ratio: {is_ratio}")
    if not (is_h2o or is_ratio):
        print(f"[CRELAY][TS] SKIPPED: H2O={is_h2o}, Ratio={is_ratio}")
        return

    print(f"[CRELAY][TS] INSTALLING PATCH...")
    try:
        from CRELAY.sparsity.token_sparsity.vllm_ts_patch import install_token_sparsity_patch
        install_token_sparsity_patch(verbose=True)
        print(f"[CRELAY][TS] ✅ INSTALLED")
    except Exception as e:
        print(f"[CRELAY][TS] INSTALLATION FAILED: {e}")
        import traceback; traceback.print_exc()
        raise


_HM_ROUTING_ENABLED = os.environ.get("CRELAY_HM_ROUTING", "1") not in ("0",
                                                                      "false",
                                                                      "False")


def _tp_info():
    try:
        from vllm.distributed.parallel_state import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size)
        return (int(get_tensor_model_parallel_world_size()),
                int(get_tensor_model_parallel_rank()))
    except Exception:
        return 1, 0


from .merge_core import resolve_layer_plan


def patch_vllm_for_head_merge():
    per_layer_k_json = os.environ.get("CRELAY_HM_PER_LAYER_K")
    cluster_dir = os.environ.get("CRELAY_HM_CLUSTER_DIR")
    if not per_layer_k_json or not cluster_dir:
        print("[vLLM-Worker] Head-merge config not found, skipping")
        return

    if _HM_ROUTING_ENABLED:
        from .hm_attention_patch import install_hm_attention_backend
        install_hm_attention_backend()
    else:
        print("[vLLM-Worker] CRELAY_HM_ROUTING=0 -- using vLLM's stock "
              "contiguous query->KV map (legacy, incorrect for unequal "
              "clusters)")

    print("[vLLM-Worker] Applying head-merge patch (cache-reducing)...")
    try:
        per_layer_k = json.loads(per_layer_k_json)
    except Exception as e:
        raise RuntimeError(
            f"[vLLM-Worker] CRELAY_HM_PER_LAYER_K is not valid JSON: {e}. The "
            f"plan did not survive the environment round-trip; refusing to "
            f"serve an unmerged model under a merged label.") from e

    clusters_by_layer = {}
    for li in range(len(per_layer_k)):
        f = Path(cluster_dir) / f"layer_{li}_out_cluster.json"
        if f.exists():
            with open(f) as fp:
                clusters_by_layer[li] = json.load(fp)
    print(f"[vLLM-Worker] Loaded {len(clusters_by_layer)} cluster files")

    merge_op = (os.environ.get("CRELAY_HM_MERGE_OP", "mean").strip().lower()
                or "mean")
    merge_weights_by_layer = {}
    if merge_op != "mean":
        for li in clusters_by_layer:
            wf = Path(cluster_dir) / f"layer_{li}_merge_weights_{merge_op}.json"
            if wf.exists():
                with open(wf) as fp:
                    merge_weights_by_layer[li] = json.load(fp)
        if not merge_weights_by_layer:
            raise RuntimeError(
                f"[vLLM-Worker] CRELAY_HM_MERGE_OP={merge_op} but no "
                f"layer_*_merge_weights_{merge_op}.json in {cluster_dir} -- "
                f"refusing to fall back to mean silently.")
        print(f"[vLLM-Worker] Merge operator: {merge_op} "
              f"({len(merge_weights_by_layer)} weight files)")

    _TP = [None, None]

    def _tp():
        if _TP[0] is None:
            _TP[0], _TP[1] = _tp_info()
            if _TP[0] > 1:
                print(f"[vLLM-Worker] Tensor parallelism: tp_size={_TP[0]} "
                      f"rank={_TP[1]}. per_layer_k / cluster files are GLOBAL and "
                      f"are mapped onto this rank's KV slice; clusters may not "
                      f"straddle rank boundaries.")
            else:
                print("[vLLM-Worker] Tensor parallelism: tp_size=1 (single rank)")
        return _TP

    attn_classes = _safe_imports()
    if not attn_classes:
        raise RuntimeError(
            "[vLLM-Worker] head-merge was requested but no vLLM attention "
            "class could be imported; nothing would be patched and the run "
            "would serve an unmerged model under a merged label.")

    import torch

    def _make_avg_matrix(clusters, K, H_kv, device, dtype, layer_idx=None):
        rows = None
        if merge_op != "mean":
            rows = merge_weights_by_layer.get(layer_idx)
            if rows is None:
                raise RuntimeError(
                    f"[vLLM-Worker] merge_op={merge_op}: no weight rows for "
                    f"merged layer {layer_idx} -- refusing silent mean.")
        from .merge_core import mixing_weights
        W = mixing_weights(list(clusters[:K]), H_kv, rows=rows,
                           layer_idx=layer_idx)
        return torch.tensor(W, device=device, dtype=dtype)

    _layer_idx_by_class: dict = {}

    _patch_stats = {"reduced": 0, "skipped": 0, "total": 0}

    def _mk_wrappers_llama(AttnClass):
        if getattr(AttnClass, "_crelay_hm_patched", False):
            print(f"[vLLM-Worker] {AttnClass.__name__} already patched, skipping")
            return None, None

        _orig_init = AttnClass.__init__
        _orig_fwd = AttnClass.forward
        _layer_idx_by_class.setdefault(AttnClass.__name__, [0])
        ctr = _layer_idx_by_class[AttnClass.__name__]

        def new_init(self, *args, **kwargs):
            out = _orig_init(self, *args, **kwargs)
            idx = ctr[0]; ctr[0] += 1
            _patch_stats["total"] += 1

            H_q = int(getattr(self, "num_heads"))
            H_kv_orig = int(getattr(self, "num_kv_heads", H_q))
            tp_size, tp_rank = _tp()
            H_q_total = int(getattr(self, "total_num_heads", H_q * tp_size))
            H_kv_total = int(getattr(self, "total_num_kv_heads",
                                    H_kv_orig * tp_size))
            K_global = (per_layer_k[idx] if idx < len(per_layer_k)
                        else H_kv_total)

            K, cl, enabled = resolve_layer_plan(
                idx, K_global, clusters_by_layer.get(idx),
                H_q, H_kv_orig, H_q_total, H_kv_total, tp_size, tp_rank)

            self._hm_layer = idx
            self._hm_H_q = H_q
            self._hm_H_kv = H_kv_orig
            self._hm_K = K
            self._hm_enabled = enabled
            self._hm_W = None

            if self._hm_enabled:
                self._hm_clusters = cl

                self.num_kv_heads = K
                if hasattr(self, "attn"):
                    self.attn.num_kv_heads = K
                    impl = getattr(self.attn, "impl", None)
                    if impl is not None and hasattr(impl, "num_kv_heads"):
                        impl.num_kv_heads = K

                tag = "GQA" if H_kv_orig != H_q else "MHA"
                _patch_stats["reduced"] += 1
                print(f"[vLLM-Worker] [Llama] L{idx} {tag}: KV {H_kv_orig} → {K} per-rank "
                      f"(global {H_kv_total} → {K_global}, tp={tp_size}) (PERMANENT)")
            else:
                _patch_stats["skipped"] += 1
                print(f"[vLLM-Worker] [Llama] L{idx}: no reduction (K_local={K}, H_kv_local={H_kv_orig}, K_global={K_global}, H_kv_global={H_kv_total})")
            return out

        def new_forward(self, *args, **kwargs):
            if not getattr(self, "_hm_enabled", False):
                return _orig_fwd(self, *args, **kwargs)

            positions = kwargs.get('positions', args[0] if len(args) > 0 else None)
            hidden_states = kwargs.get('hidden_states', args[1] if len(args) > 1 else None)
            attn_metadata = kwargs.get('attn_metadata', args[3] if len(args) > 3 else None)

            if hidden_states is None:
                raise RuntimeError(
                    f"[HM] L{self._hm_layer}: unexpected forward signature; "
                    f"cannot safely delegate to original forward after KV reduction."
                )

            device = hidden_states.device
            T = hidden_states.shape[0]

            qkv, _ = self.qkv_proj(hidden_states)
            H_q, H_kv_orig, Hd, K = self._hm_H_q, self._hm_H_kv, self.head_dim, self._hm_K
            q_size = H_q * Hd
            kv_size = H_kv_orig * Hd

            q = qkv[:, :q_size].reshape(T, H_q, Hd)
            k = qkv[:, q_size:q_size + kv_size].reshape(T, H_kv_orig, Hd)
            v = qkv[:, q_size + kv_size:].reshape(T, H_kv_orig, Hd)

            if positions is not None and hasattr(self, "rotary_emb"):
                q, k = self.rotary_emb(positions, q, k)

            if self._hm_W is None:
                dtype_W = k.dtype if k.is_floating_point() else torch.float32
                self._hm_W = _make_avg_matrix(self._hm_clusters, K, H_kv_orig, device, dtype_W, self._hm_layer)
                if _HM_ROUTING_ENABLED:
                    from .hm_attention_patch import (attach_routing,
                                                     assert_triton_backend)
                    assert_triton_backend(self.attn)
                    _r = attach_routing(self.attn, self._hm_clusters, H_q,
                                        H_kv_orig, device=device)
                    print(f"[vLLM-Worker] [{type(self).__name__}] "
                          f"L{self._hm_layer} routing: K={K} "
                          f"sizes={_r[2].tolist()} "
                          f"lane_eff={self.attn._hm_lane_efficiency:.1%}")

            W = self._hm_W
            k_red = torch.einsum('kh,thd->tkd', W, k)
            v_red = torch.einsum('kh,thd->tkd', W, v)

            q_flat = q.reshape(T, H_q * Hd).contiguous()
            k_flat = k_red.reshape(T, K * Hd).contiguous()
            v_flat = v_red.reshape(T, K * Hd).contiguous()

            out = self.attn(q_flat, k_flat, v_flat, attn_metadata)
            output, _ = self.o_proj(out)
            return output

        AttnClass._crelay_hm_patched = True
        return new_init, new_forward

    def _mk_wrappers_gemma3(AttnClass):
        if getattr(AttnClass, "_crelay_hm_patched", False):
            print(f"[vLLM-Worker] {AttnClass.__name__} already patched, skipping")
            return None, None

        _orig_init = AttnClass.__init__
        _orig_fwd = AttnClass.forward
        _layer_idx_by_class.setdefault(AttnClass.__name__, [0])
        ctr = _layer_idx_by_class[AttnClass.__name__]

        def new_init(self, *args, **kwargs):
            out = _orig_init(self, *args, **kwargs)
            idx = ctr[0]; ctr[0] += 1
            _patch_stats["total"] += 1

            H_q = int(getattr(self, "num_heads"))
            H_kv_orig = int(getattr(self, "num_kv_heads", H_q))
            tp_size, tp_rank = _tp()
            H_q_total = int(getattr(self, "total_num_heads", H_q * tp_size))
            H_kv_total = int(getattr(self, "total_num_kv_heads",
                                    H_kv_orig * tp_size))
            K_global = (per_layer_k[idx] if idx < len(per_layer_k)
                        else H_kv_total)

            K, cl, enabled = resolve_layer_plan(
                idx, K_global, clusters_by_layer.get(idx),
                H_q, H_kv_orig, H_q_total, H_kv_total, tp_size, tp_rank)

            self._hm_layer = idx
            self._hm_H_q = H_q
            self._hm_H_kv = H_kv_orig
            self._hm_K = K
            self._hm_enabled = enabled
            self._hm_W = None

            if self._hm_enabled:
                self._hm_clusters = cl

                self.num_kv_heads = K
                self.kv_size = K * self.head_dim
                if hasattr(self, "attn"):
                    self.attn.num_kv_heads = K
                    impl = getattr(self.attn, "impl", None)
                    if impl is not None and hasattr(impl, "num_kv_heads"):
                        impl.num_kv_heads = K

                _patch_stats["reduced"] += 1
                print(f"[vLLM-Worker] [Gemma3] L{idx}: KV {H_kv_orig} → {K} per-rank "
                      f"(global {H_kv_total} → {K_global}, tp={tp_size}) (PERMANENT)")
            else:
                _patch_stats["skipped"] += 1
                print(f"[vLLM-Worker] [Gemma3] L{idx}: no reduction (K_local={K}, H_kv_local={H_kv_orig}, K_global={K_global}, H_kv_global={H_kv_total})")
            return out

        def new_forward(self, positions, hidden_states, **kwargs):
            if not getattr(self, "_hm_enabled", False):
                return _orig_fwd(self, positions, hidden_states, **kwargs)

            T = hidden_states.shape[0]
            H_q, H_kv_orig, Hd, K = self._hm_H_q, self._hm_H_kv, self.head_dim, self._hm_K

            qkv, _ = self.qkv_proj(hidden_states)
            q_size = H_q * Hd
            kv_size_orig = H_kv_orig * Hd
            q = qkv[..., :q_size]
            k = qkv[..., q_size:q_size + kv_size_orig]
            v = qkv[..., q_size + kv_size_orig:q_size + 2 * kv_size_orig]

            q = q.unflatten(-1, (H_q, Hd))
            q = self.q_norm(q)
            q = q.flatten(-2, -1)

            k = k.unflatten(-1, (H_kv_orig, Hd))
            k = self.k_norm(k)

            v = v.view(T, H_kv_orig, Hd)

            k_flat_for_rope = k.reshape(T, H_kv_orig * Hd)
            q, k_flat_for_rope = self.rotary_emb(positions, q, k_flat_for_rope)
            k = k_flat_for_rope.reshape(T, H_kv_orig, Hd)

            if self._hm_W is None:
                dtype_W = k.dtype if k.is_floating_point() else torch.float32
                self._hm_W = _make_avg_matrix(self._hm_clusters, K, H_kv_orig, k.device, dtype_W, self._hm_layer)
                if _HM_ROUTING_ENABLED:
                    from .hm_attention_patch import (attach_routing,
                                                     assert_triton_backend)
                    assert_triton_backend(self.attn)
                    _r = attach_routing(self.attn, self._hm_clusters, H_q,
                                        H_kv_orig, device=k.device)
                    print(f"[vLLM-Worker] [{type(self).__name__}] "
                          f"L{self._hm_layer} routing: K={K} "
                          f"sizes={_r[2].tolist()} "
                          f"lane_eff={self.attn._hm_lane_efficiency:.1%}")
            W = self._hm_W

            k_red = torch.einsum('kh,thd->tkd', W, k)
            v_red = torch.einsum('kh,thd->tkd', W, v)

            q_flat = q.contiguous() if q.dim() == 2 else q.reshape(T, H_q * Hd).contiguous()
            k_flat = k_red.reshape(T, K * Hd).contiguous()
            v_flat = v_red.reshape(T, K * Hd).contiguous()

            attn_output = self.attn(q_flat, k_flat, v_flat)
            output, _ = self.o_proj(attn_output)
            return output

        AttnClass._crelay_hm_patched = True
        return new_init, new_forward


    def _mk_wrappers_qwen2(AttnClass):
        if getattr(AttnClass, "_crelay_hm_patched", False):
            print(f"[vLLM-Worker] {AttnClass.__name__} already patched, skipping")
            return None, None

        _orig_init = AttnClass.__init__
        _orig_fwd = AttnClass.forward
        _layer_idx_by_class.setdefault(AttnClass.__name__, [0])
        ctr = _layer_idx_by_class[AttnClass.__name__]

        def new_init(self, *args, **kwargs):
            out = _orig_init(self, *args, **kwargs)
            idx = ctr[0]; ctr[0] += 1
            _patch_stats["total"] += 1

            H_q = int(getattr(self, "num_heads"))
            H_kv_orig = int(getattr(self, "num_kv_heads", H_q))
            tp_size, tp_rank = _tp()
            H_q_total = int(getattr(self, "total_num_heads", H_q * tp_size))
            H_kv_total = int(getattr(self, "total_num_kv_heads",
                                    H_kv_orig * tp_size))
            K_global = (per_layer_k[idx] if idx < len(per_layer_k)
                        else H_kv_total)

            K, cl, enabled = resolve_layer_plan(
                idx, K_global, clusters_by_layer.get(idx),
                H_q, H_kv_orig, H_q_total, H_kv_total, tp_size, tp_rank)

            self._hm_layer = idx
            self._hm_H_q = H_q
            self._hm_H_kv = H_kv_orig
            self._hm_K = K
            self._hm_enabled = enabled
            self._hm_W = None

            if self._hm_enabled:
                self._hm_clusters = cl

                self.num_kv_heads = K
                if hasattr(self, "kv_size"):
                    self.kv_size = K * self.head_dim
                if hasattr(self, "attn"):
                    self.attn.num_kv_heads = K
                    impl = getattr(self.attn, "impl", None)
                    if impl is not None and hasattr(impl, "num_kv_heads"):
                        impl.num_kv_heads = K

                _patch_stats["reduced"] += 1
                print(f"[vLLM-Worker] [{AttnClass.__name__}] L{idx}: KV "
                      f"{H_kv_orig} → {K} per-rank (global {H_kv_total} → "
                      f"{K_global}, tp={tp_size}) (PERMANENT)")
            else:
                _patch_stats["skipped"] += 1
                print(f"[vLLM-Worker] [{AttnClass.__name__}] L{idx}: no "
                      f"reduction (K_local={K}, H_kv_local={H_kv_orig}, "
                      f"K_global={K_global}, H_kv_global={H_kv_total})")
            return out

        def new_forward(self, *args, **kwargs):
            if not getattr(self, "_hm_enabled", False):
                return _orig_fwd(self, *args, **kwargs)

            positions = kwargs.get('positions', args[0] if len(args) > 0 else None)
            hidden_states = kwargs.get('hidden_states', args[1] if len(args) > 1 else None)
            attn_metadata = kwargs.get('attn_metadata', args[3] if len(args) > 3 else None)

            if hidden_states is None:
                raise RuntimeError(
                    f"[HM] L{self._hm_layer}: unexpected forward signature; "
                    f"cannot safely delegate to original forward after KV reduction."
                )

            device = hidden_states.device
            T = hidden_states.shape[0]
            H_q, H_kv_orig, Hd, K = self._hm_H_q, self._hm_H_kv, self.head_dim, self._hm_K

            qkv, _ = self.qkv_proj(hidden_states)
            q_size = H_q * Hd
            kv_size = H_kv_orig * Hd

            q = qkv[:, :q_size].reshape(T, H_q, Hd)
            k = qkv[:, q_size:q_size + kv_size].reshape(T, H_kv_orig, Hd)
            v = qkv[:, q_size + kv_size:].reshape(T, H_kv_orig, Hd)

            if positions is not None and hasattr(self, "rotary_emb"):
                q_flat_pre = q.reshape(T, H_q * Hd)
                k_flat_pre = k.reshape(T, H_kv_orig * Hd)
                q_flat_pre, k_flat_pre = self.rotary_emb(positions, q_flat_pre,
                                                         k_flat_pre)
                q = q_flat_pre.reshape(T, H_q, Hd)
                k = k_flat_pre.reshape(T, H_kv_orig, Hd)

            if self._hm_W is None:
                dtype_W = k.dtype if k.is_floating_point() else torch.float32
                self._hm_W = _make_avg_matrix(self._hm_clusters, K, H_kv_orig, device, dtype_W, self._hm_layer)
                if _HM_ROUTING_ENABLED:
                    from .hm_attention_patch import (attach_routing,
                                                     assert_triton_backend)
                    assert_triton_backend(self.attn)
                    _r = attach_routing(self.attn, self._hm_clusters, H_q,
                                        H_kv_orig, device=device)
                    print(f"[vLLM-Worker] [{type(self).__name__}] "
                          f"L{self._hm_layer} routing: K={K} "
                          f"sizes={_r[2].tolist()} "
                          f"lane_eff={self.attn._hm_lane_efficiency:.1%}")

            W = self._hm_W
            k_red = torch.einsum('kh,thd->tkd', W, k)
            v_red = torch.einsum('kh,thd->tkd', W, v)

            q_flat = q.reshape(T, H_q * Hd).contiguous()
            k_flat = k_red.reshape(T, K * Hd).contiguous()
            v_flat = v_red.reshape(T, K * Hd).contiguous()

            out = self.attn(q_flat, k_flat, v_flat, attn_metadata)
            output, _ = self.o_proj(out)
            return output

        AttnClass._crelay_hm_patched = True
        return new_init, new_forward

    def _mk_wrappers_falcon(AttnClass):
        if getattr(AttnClass, "_crelay_hm_patched", False):
            print(f"[vLLM-Worker] {AttnClass.__name__} already patched, skipping")
            return None, None

        _orig_init = AttnClass.__init__
        _orig_fwd = AttnClass.forward
        _layer_idx_by_class.setdefault(AttnClass.__name__, [0])
        ctr = _layer_idx_by_class[AttnClass.__name__]

        def new_init(self, *args, **kwargs):
            out = _orig_init(self, *args, **kwargs)
            idx = ctr[0]; ctr[0] += 1
            _patch_stats["total"] += 1

            H_q = int(getattr(self, "num_heads"))
            H_kv_orig = int(getattr(self, "num_kv_heads", H_q))
            tp_size, tp_rank = _tp()
            H_q_total = int(getattr(self, "total_num_heads", H_q * tp_size))
            H_kv_total = int(getattr(self, "total_num_kv_heads",
                                    H_kv_orig * tp_size))
            K_global = (per_layer_k[idx] if idx < len(per_layer_k)
                        else H_kv_total)

            K, cl, enabled = resolve_layer_plan(
                idx, K_global, clusters_by_layer.get(idx),
                H_q, H_kv_orig, H_q_total, H_kv_total, tp_size, tp_rank)

            self._hm_layer = idx
            self._hm_H_q = H_q
            self._hm_H_kv = H_kv_orig
            self._hm_K = K
            self._hm_enabled = enabled
            self._hm_W = None

            if self._hm_enabled:
                self._hm_clusters = cl

                self.num_kv_heads = K
                self.kv_size = K * self.head_dim
                if hasattr(self, "attn"):
                    self.attn.num_kv_heads = K
                    impl = getattr(self.attn, "impl", None)
                    if impl is not None and hasattr(impl, "num_kv_heads"):
                        impl.num_kv_heads = K

                _patch_stats["reduced"] += 1
                print(f"[vLLM-Worker] [Falcon] L{idx}: KV {H_kv_orig} → {K} per-rank "
                      f"(global {H_kv_total} → {K_global}, tp={tp_size}) (PERMANENT)")
            else:
                _patch_stats["skipped"] += 1
                print(f"[vLLM-Worker] [Falcon] L{idx}: no reduction (K_local={K}, H_kv_local={H_kv_orig}, K_global={K_global}, H_kv_global={H_kv_total})")
            return out

        def new_forward(self, positions, hidden_states):
            if not getattr(self, "_hm_enabled", False):
                return _orig_fwd(self, positions, hidden_states)

            device = hidden_states.device
            T = hidden_states.shape[0]

            qkv, qkv_bias = self.query_key_value(hidden_states)
            if qkv_bias is not None:
                qkv = qkv + qkv_bias

            H_q, H_kv_orig, Hd, K = self._hm_H_q, self._hm_H_kv, self.head_dim, self._hm_K
            q_size = H_q * Hd
            kv_size_orig = H_kv_orig * Hd

            q = qkv[..., :q_size].reshape(T, H_q, Hd)
            k = qkv[..., q_size:q_size + kv_size_orig].reshape(T, H_kv_orig, Hd)
            v = qkv[..., q_size + kv_size_orig:q_size + 2 * kv_size_orig].reshape(T, H_kv_orig, Hd)

            if getattr(self, "use_rotary", False) and hasattr(self, "rotary_emb"):
                q_flat_pre = q.reshape(T, H_q * Hd)
                k_flat_pre = k.reshape(T, H_kv_orig * Hd)
                q_flat_pre, k_flat_pre = self.rotary_emb(positions, q_flat_pre, k_flat_pre)
                q = q_flat_pre.reshape(T, H_q, Hd)
                k = k_flat_pre.reshape(T, H_kv_orig, Hd)

            if self._hm_W is None:
                dtype_W = k.dtype if k.is_floating_point() else torch.float32
                self._hm_W = _make_avg_matrix(self._hm_clusters, K, H_kv_orig, device, dtype_W, self._hm_layer)
                if _HM_ROUTING_ENABLED:
                    from .hm_attention_patch import (attach_routing,
                                                     assert_triton_backend)
                    assert_triton_backend(self.attn)
                    _r = attach_routing(self.attn, self._hm_clusters, H_q,
                                        H_kv_orig, device=device)
                    print(f"[vLLM-Worker] [{type(self).__name__}] "
                          f"L{self._hm_layer} routing: K={K} "
                          f"sizes={_r[2].tolist()} "
                          f"lane_eff={self.attn._hm_lane_efficiency:.1%}")

            W = self._hm_W
            k_red = torch.einsum('kh,thd->tkd', W, k)
            v_red = torch.einsum('kh,thd->tkd', W, v)

            q_flat = q.reshape(T, H_q * Hd).contiguous()
            k_flat = k_red.reshape(T, K * Hd).contiguous()
            v_flat = v_red.reshape(T, K * Hd).contiguous()

            attn_output = self.attn(q_flat, k_flat, v_flat)
            output, dense_bias = self.dense(attn_output)
            return output, dense_bias

        AttnClass._crelay_hm_patched = True
        return new_init, new_forward
    

    def _mk_wrappers_qwen3(AttnClass):
        if getattr(AttnClass, "_crelay_hm_patched", False):
            print(f"[vLLM-Worker] {AttnClass.__name__} already patched, skipping")
            return None, None

        _orig_init = AttnClass.__init__
        _orig_fwd = AttnClass.forward
        _layer_idx_by_class.setdefault(AttnClass.__name__, [0])
        ctr = _layer_idx_by_class[AttnClass.__name__]

        def new_init(self, *args, **kwargs):
            out = _orig_init(self, *args, **kwargs)
            idx = ctr[0]; ctr[0] += 1
            _patch_stats["total"] += 1

            H_q = int(getattr(self, "num_heads"))
            H_kv_orig = int(getattr(self, "num_kv_heads", H_q))
            tp_size, tp_rank = _tp()
            H_q_total = int(getattr(self, "total_num_heads", H_q * tp_size))
            H_kv_total = int(getattr(self, "total_num_kv_heads",
                                    H_kv_orig * tp_size))
            K_global = (per_layer_k[idx] if idx < len(per_layer_k)
                        else H_kv_total)

            K, cl, enabled = resolve_layer_plan(
                idx, K_global, clusters_by_layer.get(idx),
                H_q, H_kv_orig, H_q_total, H_kv_total, tp_size, tp_rank)

            self._hm_layer = idx
            self._hm_H_q = H_q
            self._hm_H_kv = H_kv_orig
            self._hm_K = K
            self._hm_enabled = enabled
            self._hm_W = None

            if self._hm_enabled:
                self._hm_clusters = cl

                self.num_kv_heads = K
                self.kv_size = K * self.head_dim
                if hasattr(self, "attn"):
                    self.attn.num_kv_heads = K
                    impl = getattr(self.attn, "impl", None)
                    if impl is not None and hasattr(impl, "num_kv_heads"):
                        impl.num_kv_heads = K

                _patch_stats["reduced"] += 1
                print(f"[vLLM-Worker] [Qwen3] L{idx}: KV {H_kv_orig} → {K} per-rank "
                      f"(global {H_kv_total} → {K_global}, tp={tp_size}) (PERMANENT)")
            else:
                _patch_stats["skipped"] += 1
                print(f"[vLLM-Worker] [Qwen3] L{idx}: no reduction (K_local={K}, H_kv_local={H_kv_orig}, K_global={K_global}, H_kv_global={H_kv_total})")
            return out

        def new_forward(self, positions, hidden_states):
            if not getattr(self, "_hm_enabled", False):
                return _orig_fwd(self, positions, hidden_states)

            H_q, H_kv_orig, Hd, K = (self._hm_H_q, self._hm_H_kv,
                                     self.head_dim, self._hm_K)
            T = hidden_states.shape[0]

            qkv, _ = self.qkv_proj(hidden_states)
            q_size = H_q * Hd
            kv_size_orig = H_kv_orig * Hd
            q = qkv[..., :q_size]
            k = qkv[..., q_size:q_size + kv_size_orig]
            v = qkv[..., q_size + kv_size_orig:q_size + 2 * kv_size_orig]

            q_by_head = q.view(*q.shape[:-1], q.shape[-1] // Hd, Hd)
            q = self.q_norm(q_by_head).view(q.shape)
            k_by_head = k.view(*k.shape[:-1], k.shape[-1] // Hd, Hd)
            k = self.k_norm(k_by_head).view(k.shape)

            q, k = self.rotary_emb(positions, q, k)

            k = k.view(T, H_kv_orig, Hd)
            v = v.view(T, H_kv_orig, Hd)

            if self._hm_W is None:
                dtype_W = k.dtype if k.is_floating_point() else torch.float32
                self._hm_W = _make_avg_matrix(self._hm_clusters, K, H_kv_orig,
                                              k.device, dtype_W, self._hm_layer)
                if _HM_ROUTING_ENABLED:
                    from .hm_attention_patch import (attach_routing,
                                                     assert_triton_backend)
                    assert_triton_backend(self.attn)
                    _r = attach_routing(self.attn, self._hm_clusters, H_q,
                                        H_kv_orig, device=k.device)
                    print(f"[vLLM-Worker] [{type(self).__name__}] "
                          f"L{self._hm_layer} routing: K={K} "
                          f"sizes={_r[2].tolist()} "
                          f"lane_eff={self.attn._hm_lane_efficiency:.1%}")

            W = self._hm_W
            k_red = torch.einsum('kh,thd->tkd', W, k)
            v_red = torch.einsum('kh,thd->tkd', W, v)

            q_flat = q.contiguous()
            k_flat = k_red.reshape(T, K * Hd).contiguous()
            v_flat = v_red.reshape(T, K * Hd).contiguous()

            attn_output = self.attn(q_flat, k_flat, v_flat)
            output, _ = self.o_proj(attn_output)
            return output

        AttnClass._crelay_hm_patched = True
        return new_init, new_forward

    def _mk_wrappers_chatglm(AttnClass):
        if getattr(AttnClass, "_crelay_hm_patched", False):
            print(f"[vLLM-Worker] {AttnClass.__name__} already patched, skipping")
            return None, None

        _orig_init = AttnClass.__init__
        _orig_fwd = AttnClass.forward
        _layer_idx_by_class.setdefault(AttnClass.__name__, [0])
        ctr = _layer_idx_by_class[AttnClass.__name__]

        def new_init(self, *args, **kwargs):
            out = _orig_init(self, *args, **kwargs)
            idx = ctr[0]; ctr[0] += 1
            _patch_stats["total"] += 1

            H_q = int(getattr(self, "num_heads"))
            H_kv_orig = int(getattr(self, "num_kv_heads", H_q))
            tp_size, tp_rank = _tp()
            H_q_total = int(getattr(self, "total_num_heads", H_q * tp_size))
            H_kv_total = int(getattr(self, "total_num_kv_heads",
                                    H_kv_orig * tp_size))
            K_global = (per_layer_k[idx] if idx < len(per_layer_k)
                        else H_kv_total)

            K, cl, enabled = resolve_layer_plan(
                idx, K_global, clusters_by_layer.get(idx),
                H_q, H_kv_orig, H_q_total, H_kv_total, tp_size, tp_rank)

            self._hm_layer = idx
            self._hm_H_q = H_q
            self._hm_H_kv = H_kv_orig
            self._hm_K = K
            self._hm_enabled = enabled
            self._hm_W = None

            if self._hm_enabled:
                self._hm_clusters = cl

                self.num_kv_heads = K
                if hasattr(self, "kv_size"):
                    self.kv_size = K * self.head_dim
                if hasattr(self, "attn"):
                    self.attn.num_kv_heads = K
                    impl = getattr(self.attn, "impl", None)
                    if impl is not None and hasattr(impl, "num_kv_heads"):
                        impl.num_kv_heads = K

                _patch_stats["reduced"] += 1
                print(f"[vLLM-Worker] [GLM] L{idx}: KV {H_kv_orig} → {K} per-rank "
                      f"(global {H_kv_total} → {K_global}, tp={tp_size}) (PERMANENT)")
            else:
                _patch_stats["skipped"] += 1
                print(f"[vLLM-Worker] [GLM] L{idx}: no reduction (K_local={K}, "
                      f"H_kv_local={H_kv_orig}, K_global={K_global}, "
                      f"H_kv_global={H_kv_total})")
            return out

        def new_forward(self, hidden_states, position_ids):
            if not getattr(self, "_hm_enabled", False):
                return _orig_fwd(self, hidden_states, position_ids)

            device = hidden_states.device
            T = hidden_states.shape[0]
            H_q, H_kv_orig, Hd, K = (self._hm_H_q, self._hm_H_kv,
                                     self.head_dim, self._hm_K)

            qkv, qkv_bias = self.query_key_value(hidden_states)
            if qkv_bias is not None:
                qkv = qkv + qkv_bias

            q_size = H_q * Hd
            kv_size_orig = H_kv_orig * Hd

            q = qkv[..., :q_size].reshape(T, H_q, Hd)
            k = qkv[..., q_size:q_size + kv_size_orig].reshape(T, H_kv_orig, Hd)
            v = qkv[..., q_size + kv_size_orig:q_size + 2 * kv_size_orig
                    ].reshape(T, H_kv_orig, Hd)

            if hasattr(self, "rotary_emb"):
                q_flat_pre = q.reshape(T, H_q * Hd)
                k_flat_pre = k.reshape(T, H_kv_orig * Hd)
                q_flat_pre, k_flat_pre = self.rotary_emb(position_ids,
                                                         q_flat_pre, k_flat_pre)
                q = q_flat_pre.reshape(T, H_q, Hd)
                k = k_flat_pre.reshape(T, H_kv_orig, Hd)

            if self._hm_W is None:
                dtype_W = k.dtype if k.is_floating_point() else torch.float32
                self._hm_W = _make_avg_matrix(self._hm_clusters, K, H_kv_orig,
                                              device, dtype_W, self._hm_layer)
                if _HM_ROUTING_ENABLED:
                    from .hm_attention_patch import (attach_routing,
                                                     assert_triton_backend)
                    assert_triton_backend(self.attn)
                    _r = attach_routing(self.attn, self._hm_clusters, H_q,
                                        H_kv_orig, device=device)
                    print(f"[vLLM-Worker] [{type(self).__name__}] "
                          f"L{self._hm_layer} routing: K={K} "
                          f"sizes={_r[2].tolist()} "
                          f"lane_eff={self.attn._hm_lane_efficiency:.1%}")

            W = self._hm_W
            k_red = torch.einsum('kh,thd->tkd', W, k)
            v_red = torch.einsum('kh,thd->tkd', W, v)

            q_flat = q.reshape(T, H_q * Hd).contiguous()
            k_flat = k_red.reshape(T, K * Hd).contiguous()
            v_flat = v_red.reshape(T, K * Hd).contiguous()

            context_layer = self.attn(q_flat, k_flat, v_flat)
            attn_output, _ = self.dense(context_layer)
            return attn_output

        AttnClass._crelay_hm_patched = True
        return new_init, new_forward

    def _mk_wrappers_glm4_moe(AttnClass):
        if getattr(AttnClass, "_crelay_hm_patched", False):
            print(f"[vLLM-Worker] {AttnClass.__name__} already patched, skipping")
            return None, None

        _orig_init = AttnClass.__init__
        _orig_fwd = AttnClass.forward
        _layer_idx_by_class.setdefault(AttnClass.__name__, [0])
        ctr = _layer_idx_by_class[AttnClass.__name__]

        def new_init(self, *args, **kwargs):
            out = _orig_init(self, *args, **kwargs)
            idx = ctr[0]; ctr[0] += 1
            _patch_stats["total"] += 1

            if per_layer_k and idx >= len(per_layer_k):
                raise RuntimeError(
                    f"[HM] {AttnClass.__name__}: layer {idx} was constructed but "
                    f"the plan covers only {len(per_layer_k)} layers. An extra "
                    f"attention layer means the per-layer K assignment cannot be "
                    f"trusted -- on this family the usual cause is MTP "
                    f"speculative decoding, which builds an additional decoder "
                    f"layer. Serve without speculative decoding, or extend the "
                    f"plan to cover it.")

            H_q = int(getattr(self, "num_heads"))
            H_kv_orig = int(getattr(self, "num_kv_heads", H_q))
            tp_size, tp_rank = _tp()
            H_q_total = int(getattr(self, "total_num_heads", H_q * tp_size))
            H_kv_total = int(getattr(self, "total_num_kv_heads",
                                    H_kv_orig * tp_size))
            K_global = (per_layer_k[idx] if idx < len(per_layer_k)
                        else H_kv_total)

            use_qk_norm = bool(getattr(self, "use_qk_norm", False))
            has_norm = (getattr(self, "q_norm", None) is not None
                        and getattr(self, "k_norm", None) is not None)
            if use_qk_norm != has_norm:
                raise RuntimeError(
                    f"[HM] {AttnClass.__name__} L{idx}: use_qk_norm="
                    f"{use_qk_norm} but q_norm/k_norm present={has_norm}. "
                    f"Refusing to merge a layer whose per-head normalisation "
                    f"cannot be reproduced.")
            self._hm_qk_norm = use_qk_norm

            K, cl, enabled = resolve_layer_plan(
                idx, K_global, clusters_by_layer.get(idx),
                H_q, H_kv_orig, H_q_total, H_kv_total, tp_size, tp_rank)

            self._hm_layer = idx
            self._hm_H_q = H_q
            self._hm_H_kv = H_kv_orig
            self._hm_K = K
            self._hm_enabled = enabled
            self._hm_W = None

            if self._hm_enabled:
                self._hm_clusters = cl

                self.num_kv_heads = K
                self.kv_size = K * self.head_dim
                if hasattr(self, "attn"):
                    self.attn.num_kv_heads = K
                    impl = getattr(self.attn, "impl", None)
                    if impl is not None and hasattr(impl, "num_kv_heads"):
                        impl.num_kv_heads = K

                _patch_stats["reduced"] += 1
                print(f"[vLLM-Worker] [GLM4-MoE] L{idx}: KV {H_kv_orig} → {K} "
                      f"per-rank (global {H_kv_total} → {K_global}, "
                      f"tp={tp_size}, qk_norm={use_qk_norm}) (PERMANENT)")
            else:
                _patch_stats["skipped"] += 1
                print(f"[vLLM-Worker] [GLM4-MoE] L{idx}: no reduction "
                      f"(K_local={K}, H_kv_local={H_kv_orig}, "
                      f"K_global={K_global}, H_kv_global={H_kv_total})")
            return out

        def new_forward(self, positions, hidden_states):
            if not getattr(self, "_hm_enabled", False):
                return _orig_fwd(self, positions, hidden_states)

            H_q, H_kv_orig, Hd, K = (self._hm_H_q, self._hm_H_kv,
                                     self.head_dim, self._hm_K)
            T = hidden_states.shape[0]

            qkv, _ = self.qkv_proj(hidden_states)
            q_size = H_q * Hd
            kv_size_orig = H_kv_orig * Hd
            q = qkv[..., :q_size]
            k = qkv[..., q_size:q_size + kv_size_orig]
            v = qkv[..., q_size + kv_size_orig:q_size + 2 * kv_size_orig]

            if self._hm_qk_norm:
                q_by_head = q.view(*q.shape[:-1], q.shape[-1] // Hd, Hd)
                q = self.q_norm(q_by_head).view(q.shape)
                k_by_head = k.view(*k.shape[:-1], k.shape[-1] // Hd, Hd)
                k = self.k_norm(k_by_head).view(k.shape)

            q, k = self.rotary_emb(positions, q, k)

            k = k.view(T, H_kv_orig, Hd)
            v = v.view(T, H_kv_orig, Hd)

            if self._hm_W is None:
                dtype_W = k.dtype if k.is_floating_point() else torch.float32
                self._hm_W = _make_avg_matrix(self._hm_clusters, K, H_kv_orig,
                                              k.device, dtype_W, self._hm_layer)
                if _HM_ROUTING_ENABLED:
                    from .hm_attention_patch import (attach_routing,
                                                     assert_triton_backend)
                    assert_triton_backend(self.attn)
                    _r = attach_routing(self.attn, self._hm_clusters, H_q,
                                        H_kv_orig, device=k.device)
                    print(f"[vLLM-Worker] [{type(self).__name__}] "
                          f"L{self._hm_layer} routing: K={K} "
                          f"sizes={_r[2].tolist()} "
                          f"lane_eff={self.attn._hm_lane_efficiency:.1%}")

            W = self._hm_W
            k_red = torch.einsum('kh,thd->tkd', W, k)
            v_red = torch.einsum('kh,thd->tkd', W, v)

            q_flat = q.contiguous()
            k_flat = k_red.reshape(T, K * Hd).contiguous()
            v_flat = v_red.reshape(T, K * Hd).contiguous()

            attn_output = self.attn(q_flat, k_flat, v_flat)
            output, _ = self.o_proj(attn_output)
            return output

        AttnClass._crelay_hm_patched = True
        return new_init, new_forward

    builders = {
        "LlamaAttention": _mk_wrappers_llama,
        "FalconAttention": _mk_wrappers_falcon,
        "Gemma3Attention": _mk_wrappers_gemma3,
        "Qwen2Attention": _mk_wrappers_qwen2,
        "Qwen3Attention": _mk_wrappers_qwen3,
        "GLMAttention": _mk_wrappers_chatglm,
        "Glm4Attention": _mk_wrappers_qwen2,
        "Glm4MoeAttention": _mk_wrappers_glm4_moe,
    }

    def _with_eager_setup(new_init):
        def init(self, *args, **kwargs):
            out = new_init(self, *args, **kwargs)
            if not getattr(self, "_hm_enabled", False) or self._hm_W is not None:
                return out
            params = self.parameters() if hasattr(self, "parameters") else ()
            p = next((p for p in params if p.is_floating_point()), None)
            if p is None or p.device.type != "cuda":
                return out
            self._hm_W = _make_avg_matrix(self._hm_clusters, self._hm_K,
                                          self._hm_H_kv, p.device, self.attn.dtype,
                                          self._hm_layer)
            if _HM_ROUTING_ENABLED:
                from .hm_attention_patch import (attach_routing,
                                                 assert_triton_backend)
                assert_triton_backend(self.attn)
                _r = attach_routing(self.attn, self._hm_clusters, self._hm_H_q,
                                    self._hm_H_kv, device=p.device)
                print(f"[vLLM-Worker] [{type(self).__name__}] "
                      f"L{self._hm_layer} routing: K={self._hm_K} "
                      f"sizes={_r[2].tolist()} "
                      f"lane_eff={self.attn._hm_lane_efficiency:.1%} (at init)")
            return out
        return init

    installed = []
    failed = []
    for name, Cls in attn_classes.items():
        builder = builders.get(name)
        if builder is None:
            print(f"[vLLM-Worker] No builder registered for {name}, skipping")
            continue
        try:
            new_init, new_fwd = builder(Cls)
            if new_init is None:
                installed.append(name)
                continue
            Cls.__init__, Cls.forward = _with_eager_setup(new_init), new_fwd
            installed.append(name)
            print(f"[vLLM-Worker] ✓ Patched {name}")
        except Exception as e:
            failed.append(f"{name}: {type(e).__name__}: {e}")

    if failed:
        raise RuntimeError(
            "[vLLM-Worker] head-merge builders failed to install: "
            + "; ".join(failed)
            + ". Those attention classes would run unmerged under a merged "
              "label. Refusing to continue.")
    if not installed:
        raise RuntimeError(
            f"[vLLM-Worker] head-merge was requested but no attention class "
            f"could be patched. Importable classes: {sorted(attn_classes)}; "
            f"builders registered for: {sorted(builders)}. Add a builder for "
            f"the served architecture in patch_vllm_for_head_merge.")

    print(f"[vLLM-Worker] ✓ Head-merge patch installed for "
          f"{', '.join(installed)} (per-layer counters verified after model "
          f"load)")

    import sys
    sys.modules[__name__]._crelay_patch_stats = _patch_stats
    sys.modules[__name__]._crelay_layer_idx_by_class = _layer_idx_by_class
    from .verify import install_post_load_verifier
    H_kv_env = int(os.environ.get("CRELAY_HM_H_KV", "0") or 0)
    if H_kv_env:
        install_post_load_verifier(
            per_layer_k, H_kv_env,
            tp_size=int(os.environ.get("CRELAY_HM_TP_SIZE", "1") or 1))