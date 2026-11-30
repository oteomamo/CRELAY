from __future__ import annotations

import sys

import torch


class _Capture:
    def __init__(self, attn_modules):
        self.by_layer = {}
        self._mod2idx = {id(m): li for li, m in attn_modules.items()}
        self._modules = list(attn_modules.values())
        self._patched = []

    def __enter__(self):
        for mod_name in {type(m).__module__ for m in self._modules}:
            tmod = sys.modules.get(mod_name)
            orig = getattr(tmod, "eager_attention_forward", None)
            if orig is None:
                continue
            self._patched.append((tmod, orig))

            def make(orig_fn):
                def wrapper(module, query, key, value, *a, **kw):
                    li = self._mod2idx.get(id(module))
                    if li is not None and li not in self.by_layer:
                        sc = getattr(module, "scaling", None)
                        if sc is None:
                            hd = getattr(module, "head_dim", None) or query.shape[-1]
                            sc = float(hd) ** -0.5
                        self.by_layer[li] = (query.detach()[0].float(),
                                             key.detach()[0].float(),
                                             value.detach()[0].float(),
                                             float(sc))
                    return orig_fn(module, query, key, value, *a, **kw)
                return wrapper

            tmod.eager_attention_forward = make(orig)
        if not self._patched:
            raise RuntimeError(
                "[capture] no eager_attention_forward found to patch; the "
                "model must be loaded with attn_implementation='eager'.")
        return self

    def __exit__(self, *exc):
        for tmod, fn in self._patched:
            tmod.eager_attention_forward = fn
        return False


def capture_qkv(model, tokenizer, prompts, target_layers, device="cuda",
                max_length=256):
    from .utils import get_transformer_layers

    layers = get_transformer_layers(model)
    attn_mods = {}
    for li in target_layers:
        blk = layers[li]
        a = getattr(blk, "self_attn", None) or getattr(blk, "self_attention", None) \
            or getattr(blk, "attn", None)
        if a is None:
            raise RuntimeError(f"[capture] layer {li}: no attention submodule")
        attn_mods[li] = a

    cap = _Capture(attn_mods)
    out = {}
    with cap:
        for p in prompts:
            cap.by_layer.clear()
            enc = tokenizer(p, return_tensors="pt", truncation=True,
                            max_length=max_length).to(device)
            with torch.inference_mode():
                model(**enc, use_cache=False)
            for li, tup in cap.by_layer.items():
                out.setdefault(li, []).append(tup)
    merged = {}
    for li, runs in out.items():
        q = torch.cat([r[0] for r in runs], dim=1)
        k = torch.cat([r[1] for r in runs], dim=1)
        v = torch.cat([r[2] for r in runs], dim=1)
        merged[li] = (q, k, v, runs[0][3])
    return merged
