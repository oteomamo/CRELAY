from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Sequence, Tuple


class MergeNotApplied(RuntimeError):
    pass


def _required() -> bool:
    return os.environ.get("CRELAY_HM_REQUIRE_PATCH", "1").strip().lower() \
        not in ("0", "off", "false", "no")


def expected_merged_layers(per_layer_k: Sequence[int], H_kv: int) -> List[int]:
    return [i for i, k in enumerate(per_layer_k) if int(k) < int(H_kv)]


def read_patch_stats() -> Dict[str, int]:
    from . import vllm_worker_init as vwi
    return dict(getattr(vwi, "_crelay_patch_stats", None)
                or {"total": 0, "reduced": 0, "skipped": 0})


def assert_patch_stats(per_layer_k: Sequence[int], H_kv: int,
                       where: str = "") -> Dict[str, int]:
    stats = read_patch_stats()
    want = expected_merged_layers(per_layer_k, H_kv)
    tag = f" ({where})" if where else ""

    if not want:
        return stats

    if stats["total"] == 0:
        raise MergeNotApplied(
            f"[CRELAY-HM]{tag} a {len(want)}-layer reduction was requested but "
            f"CRELAY's patched __init__ never ran for a single attention layer. "
            f"The served model's attention class is not in the dispatch table in "
            f"vllm_worker_init.patch_vllm_for_head_merge. The run would have "
            f"reported BASELINE numbers under a merged label. Add a builder for "
            f"this architecture, or do not label the run as merged.")

    if stats["reduced"] == 0:
        raise MergeNotApplied(
            f"[CRELAY-HM]{tag} {stats['total']} attention layers were "
            f"constructed through CRELAY's patch but NONE was reduced, while "
            f"the plan asks for {len(want)} merged layers {want[:8]}"
            f"{'...' if len(want) > 8 else ''}. Either the cluster directory is "
            f"empty or per_layer_k did not survive the env round-trip.")
    return stats


def find_attention_blocks(model) -> List[Tuple[str, Any]]:
    try:
        from vllm.attention.layer import Attention
    except Exception:
        return []
    out = []
    for name, mod in model.named_modules():
        for child in mod.children():
            if isinstance(child, Attention):
                out.append((name, mod))
                break
    return out


def inspect_model(model, per_layer_k: Optional[Sequence[int]] = None,
                  H_kv: Optional[int] = None) -> Dict[str, Any]:
    blocks = find_attention_blocks(model)
    seen, merged, untouched = [], [], []
    k_by_layer: Dict[int, int] = {}
    for name, mod in blocks:
        li = getattr(mod, "_hm_layer", None)
        if li is None:
            untouched.append(name)
            continue
        seen.append(int(li))
        k = getattr(mod, "_hm_K", None)
        if k is not None:
            k_by_layer[int(li)] = int(k)
        if getattr(mod, "_hm_enabled", False):
            merged.append(int(li))
    info = {
        "attention_blocks": len(blocks),
        "patched": sorted(seen),
        "merged": sorted(merged),
        "untouched": untouched,
        "classes": sorted({type(m).__name__ for _n, m in blocks}),
        "k_by_layer": k_by_layer,
    }
    if per_layer_k is not None and H_kv is not None:
        want = set(expected_merged_layers(per_layer_k, H_kv))
        info["expected"] = sorted(want)
        info["missing"] = sorted(want - set(merged))
        info["unexpected"] = sorted(set(merged) - want)
        info["wrong_k"] = sorted(
            (li, k_by_layer[li], int(per_layer_k[li]))
            for li in k_by_layer
            if li < len(per_layer_k) and k_by_layer[li] != int(per_layer_k[li]))
    return info


def assert_model_merged(model, per_layer_k: Sequence[int], H_kv: int,
                        tp_size: int = 1, verbose: bool = True) -> Dict[str, Any]:
    want = expected_merged_layers(per_layer_k, H_kv)
    if not want:
        return {"expected": [], "merged": []}

    info = inspect_model(model, per_layer_k, H_kv)

    if not info["attention_blocks"]:
        msg = ("[CRELAY-HM] could not locate any vLLM Attention layer on the "
               "constructed model, so the merge cannot be verified. Refusing to "
               "report a merged run that was never checked.")
        if _required():
            raise MergeNotApplied(msg)
        print("[CRELAY-HM][WARN] " + msg, flush=True)
        return info

    if info["untouched"]:
        raise MergeNotApplied(
            f"[CRELAY-HM] {len(info['untouched'])} of "
            f"{info['attention_blocks']} attention blocks were never seen by "
            f"CRELAY's patched __init__ (classes present: {info['classes']}). "
            f"First few: {info['untouched'][:5]}. This architecture has no "
            f"builder in vllm_worker_init's dispatch table; the run would have "
            f"reported BASELINE numbers under a merged label.")

    if not info["merged"]:
        raise MergeNotApplied(
            f"[CRELAY-HM] every attention block was patched but NONE ended up "
            f"merged, while the plan asks for {len(want)} merged layers. "
            f"Expected {want[:8]}{'...' if len(want) > 8 else ''}; the cluster "
            f"directory or per_layer_k did not reach the worker.")

    if info.get("missing"):
        detail = (f"[CRELAY-HM] {len(info['missing'])} planned layers are NOT "
                  f"merged on this rank: {info['missing'][:12]}")
        if tp_size > 1:
            print(detail + " (tp_size>1: legitimate when every cluster landing "
                           "on this rank is a singleton)", flush=True)
        elif _required():
            raise MergeNotApplied(
                detail + ". At tp_size=1 every planned layer must merge. Set "
                         "CRELAY_HM_REQUIRE_PATCH=0 to downgrade this to a "
                         "warning and accept an under-applied plan.")
        else:
            print("[CRELAY-HM][WARN] " + detail, flush=True)

    if info.get("wrong_k") and tp_size == 1:
        detail = ", ".join(f"L{li}: serving K={got}, plan says K={want}"
                           for li, got, want in info["wrong_k"][:8])
        raise MergeNotApplied(
            f"[CRELAY-HM] {len(info['wrong_k'])} layers are merged at a "
            f"different K than the plan asks for -- {detail}. The cluster "
            f"directory and per_layer_k describe different runs.")

    if info.get("unexpected"):
        raise MergeNotApplied(
            f"[CRELAY-HM] layers {info['unexpected'][:12]} are merged but the "
            f"plan did not ask for them; the layer indexing in the worker "
            f"disagrees with the plan.")

    if verbose:
        print(f"[CRELAY-HM] verified: {len(info['merged'])}/{len(want)} planned "
              f"layers merged across {info['attention_blocks']} attention blocks "
              f"({', '.join(info['classes'])})", flush=True)
    return info


_HOOK_INSTALLED = False


def install_post_load_verifier(per_layer_k: Sequence[int], H_kv: int,
                               tp_size: int = 1) -> bool:
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return True
    want = expected_merged_layers(per_layer_k, H_kv)
    if not want:
        return False

    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    orig = GPUModelRunner.load_model

    def load_model(self, *a, **kw):
        out = orig(self, *a, **kw)
        assert_model_merged(self.get_model(), per_layer_k, H_kv, tp_size=tp_size)
        return out

    GPUModelRunner.load_model = load_model
    _HOOK_INSTALLED = True
    print("[CRELAY-HM] post-load merge verifier installed on "
          "vllm.v1.worker.gpu_model_runner.GPUModelRunner.load_model", flush=True)
    return True
