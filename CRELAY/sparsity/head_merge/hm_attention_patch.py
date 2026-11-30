import threading

_tls = threading.local()

_INSTALLED = False


def attach_routing(attn_module, clusters, num_query_heads, num_kv_heads_orig,
                   device=None):
    from .triton_hm_attention import build_hm_routing, routing_efficiency

    if device is None:
        for attr in ("_k_scale", "_v_scale"):
            t = getattr(attn_module, attr, None)
            if t is not None and hasattr(t, "device"):
                device = t.device
                break
    if device is None:
        import torch
        device = torch.device("cuda")

    routing = build_hm_routing(clusters, num_query_heads, num_kv_heads_orig,
                               device)
    attn_module._hm_routing = routing
    attn_module._hm_lane_efficiency = routing_efficiency(routing[2].tolist())
    return routing


def install_hm_attention_backend(verbose=True):
    global _INSTALLED
    if _INSTALLED:
        return True

    try:
        from vllm.v1.attention.backends import triton_attn as _ta
    except Exception as e:
        raise RuntimeError(
            f"[CRELAY-HM] cannot import vLLM's Triton attention backend: {e}. "
            f"CRELAY head-merge with arbitrary K requires "
            f"VLLM_ATTENTION_BACKEND=TRITON_ATTN.") from e

    from .triton_hm_attention import hm_unified_attention

    _orig_unified_attention = _ta.unified_attention
    _orig_forward = _ta.TritonAttentionImpl.forward

    def _dispatching_unified_attention(**kwargs):
        routing = getattr(_tls, "routing", None)
        if routing is None:
            return _orig_unified_attention(**kwargs)
        q_head_map, group_starts, group_sizes, max_group_size = routing
        return hm_unified_attention(
            **kwargs,
            q_head_map=q_head_map,
            group_starts=group_starts,
            group_sizes=group_sizes,
            max_group_size=max_group_size,
        )

    def _forward(self, layer, query, key, value, kv_cache, attn_metadata,
                 output=None, output_scale=None, output_block_scale=None):
        _tls.routing = getattr(layer, "_hm_routing", None)
        try:
            return _orig_forward(self, layer, query, key, value, kv_cache,
                                 attn_metadata, output=output,
                                 output_scale=output_scale,
                                 output_block_scale=output_block_scale)
        finally:
            _tls.routing = None

    _ta.unified_attention = _dispatching_unified_attention
    _ta.TritonAttentionImpl.forward = _forward
    _INSTALLED = True

    if verbose:
        print("[CRELAY-HM] arbitrary-K Triton attention installed "
              "(query->KV routing is explicit; K need not divide H_q)")
    return True


def assert_triton_backend(attn_module):
    impl = getattr(attn_module, "impl", None)
    name = type(impl).__name__ if impl is not None else "<none>"
    if "Triton" not in name:
        raise RuntimeError(
            f"[CRELAY-HM] layer is using attention backend impl '{name}', which "
            f"hard-codes the contiguous query->KV map and cannot express "
            f"CRELAY's clusters. Set VLLM_ATTENTION_BACKEND=TRITON_ATTN.")
    return True
