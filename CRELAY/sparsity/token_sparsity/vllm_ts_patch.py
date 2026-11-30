from __future__ import annotations
import os
import math
from typing import List, Set

try:
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
except Exception as e:
    print(f"[CRELAY][TS] Import failed: {e}")
    FullAttentionManager = None
    KVCacheBlock = None


def _env(*keys, default=None):
    for k in keys:
        v = os.getenv(k)
        if v is not None:
            return v
    return default


def _get_h2o_params_from_env() -> dict:
    out = {}
    hh_ratio = _env("CRELAY_H2O_HH_RATIO")
    recent_ratio = _env("CRELAY_H2O_RECENT_RATIO")
    if hh_ratio is not None or recent_ratio is not None:
        out["mode"] = "ratio"
        out["hh_ratio"] = float(hh_ratio) if hh_ratio else 0.1
        out["recent_ratio"] = float(recent_ratio) if recent_ratio else 0.1
    else:
        out["mode"] = "absolute"
        out["hh_size"] = int(_env("CRELAY_H2O_HH_SIZE", default="256"))
        out["recent_size"] = int(_env("CRELAY_H2O_RECENT_SIZE", default="256"))
    return out


def _resolve_h2o_sizes(params: dict, current_seq_len: int) -> tuple:
    if params["mode"] == "ratio":
        hh_size = max(1, int(params["hh_ratio"] * current_seq_len))
        recent_size = max(1, int(params["recent_ratio"] * current_seq_len))
    else:
        hh_size = params["hh_size"]
        recent_size = params["recent_size"]
    return hh_size, recent_size


class H2ORequestState:
    def __init__(
        self,
        hh_block_ids: Set[int],
        recent_block_count: int,
        block_size: int,
        hh_size: int,
        recent_size: int,
        prefill_seq_len: int,
    ):
        self.hh_block_ids = hh_block_ids
        self.recent_block_count = recent_block_count
        self.block_size = block_size
        self.hh_size = hh_size
        self.recent_size = recent_size
        self.prefill_seq_len = prefill_seq_len

    def select_blocks_to_keep(self, current_blocks: List[int]) -> Set[int]:
        recent_count = min(self.recent_block_count, len(current_blocks))
        recent = set(current_blocks[-recent_count:]) if recent_count > 0 else set()

        present_hh = {b for b in current_blocks if b in self.hh_block_ids}
        return present_hh | recent


def _compute_initial_heavy_hitters(
    block_ids: List[int],
    block_size: int,
    hh_size: int,
    recent_size: int,
) -> Set[int]:
    if not block_ids:
        return set()

    recent_block_count = min(
        max(1, (recent_size + block_size - 1) // block_size),
        len(block_ids),
    )
    recent_blocks = set(block_ids[-recent_block_count:])

    candidates = [b for b in block_ids if b not in recent_blocks]
    if not candidates:
        return set()

    scored = [(b, i) for i, b in enumerate(candidates)]
    scored.sort(key=lambda x: x[1], reverse=True)

    hh_block_count = min(
        max(1, (hh_size + block_size - 1) // block_size),
        len(scored),
    )
    return {b for b, _ in scored[:hh_block_count]}


def install_token_sparsity_patch(verbose: bool = True) -> None:
    if FullAttentionManager is None:
        print("[CRELAY][TS] FullAttentionManager not found, skipping patch")
        return

    if getattr(FullAttentionManager, "_crelay_ts_patched", False):
        print("[CRELAY][TS] Already patched")
        return

    strategy = _env("CRELAY_TOKEN_STRATEGY", default="recent").lower()
    ratio = float(_env("CRELAY_TOKEN_SPARSITY_RATIO", default="1.0"))
    is_enabled = (0.0 < ratio < 1.0) or strategy == "h2o_heavy_hitter"

    if not is_enabled:
        print(f"[CRELAY][TS] Disabled (ratio={ratio}, strategy={strategy})")
        return

    debug_every_call = _env("CRELAY_H2O_DEBUG", default="0") == "1"

    if not hasattr(FullAttentionManager, "_crelay_h2o_state"):
        FullAttentionManager._crelay_h2o_state = {}

    if not hasattr(FullAttentionManager, "_crelay_eviction_stats"):
        FullAttentionManager._crelay_eviction_stats = {
            "blocks_freed": 0,
            "eviction_calls": 0,
            "prefill_selections": 0,
            "decode_evictions": 0,
            "strategy": strategy,
        }

    _orig_allocate_new_blocks = FullAttentionManager.allocate_new_blocks
    _orig_free = FullAttentionManager.free

    def _h2o_allocate_new_blocks(self, request_id: str, num_tokens: int) -> List[KVCacheBlock]:
        new_blocks = _orig_allocate_new_blocks(self, request_id, num_tokens)

        strategy = _env("CRELAY_TOKEN_STRATEGY", default="recent").lower()

        if strategy == "h2o_heavy_hitter":
            blocks = self.req_to_blocks.get(request_id, [])
            null_block = self._null_block
            alive_blocks = [b for b in blocks if b is not null_block]

            if not alive_blocks:
                return new_blocks

            block_ids = [b.block_id for b in alive_blocks]
            current_seq_len = len(alive_blocks) * self.block_size
            stats = FullAttentionManager._crelay_eviction_stats

            state = self._crelay_h2o_state.get(request_id)
            if state is None:
                params = _get_h2o_params_from_env()
                hh_size, recent_size = _resolve_h2o_sizes(params, current_seq_len)

                if hh_size <= 0 and recent_size <= 0:
                    return new_blocks

                hh_ids = _compute_initial_heavy_hitters(
                    block_ids=block_ids,
                    block_size=self.block_size,
                    hh_size=hh_size,
                    recent_size=recent_size,
                )
                recent_block_count = min(
                    max(1, (recent_size + self.block_size - 1) // self.block_size),
                    len(block_ids),
                )
                state = H2ORequestState(
                    hh_block_ids=hh_ids,
                    recent_block_count=recent_block_count,
                    block_size=self.block_size,
                    hh_size=hh_size,
                    recent_size=recent_size,
                    prefill_seq_len=current_seq_len,
                )
                self._crelay_h2o_state[request_id] = state
                stats["prefill_selections"] += 1

                if verbose:
                    print(
                        f"[H2O-PREFILL] req={request_id[:8]}.. "
                        f"seq_len={current_seq_len} "
                        f"hh_size={hh_size} recent_size={recent_size} "
                        f"hh_blocks={len(hh_ids)} recent_blocks={recent_block_count} "
                        f"(mode={params['mode']}) - HEAVY HITTERS FROZEN"
                    )

            blocks_to_keep = state.select_blocks_to_keep(block_ids)
            blocks_to_evict = [b for b in alive_blocks if b.block_id not in blocks_to_keep]

            if blocks_to_evict:
                self.block_pool.free_blocks(blocks_to_evict)
                kept_blocks = [b for b in alive_blocks if b.block_id in blocks_to_keep]
                while len(kept_blocks) < len(blocks):
                    kept_blocks.append(null_block)
                self.req_to_blocks[request_id] = kept_blocks

                stats["blocks_freed"] += len(blocks_to_evict)
                stats["eviction_calls"] += 1
                stats["decode_evictions"] += 1

                should_print = debug_every_call or (stats["eviction_calls"] % 10 == 0)
                if verbose and should_print:
                    print(
                        f"[H2O-DECODE] req={request_id[:8]}.. "
                        f"seq_len={current_seq_len} "
                        f"evicted={len(blocks_to_evict):2d} "
                        f"kept={len(blocks_to_keep):2d}/{len(alive_blocks):2d} "
                        f"(hh_frozen={len(state.hh_block_ids)} "
                        f"recent_window={state.recent_block_count})"
                    )

            return new_blocks

        else:
            ratio = float(_env("CRELAY_TOKEN_SPARSITY_RATIO", default="1.0"))
            if ratio >= 1.0:
                return new_blocks

            blocks = self.req_to_blocks.get(request_id, [])
            null_block = self._null_block
            alive_blocks = [b for b in blocks if b is not null_block]

            if len(alive_blocks) <= 1:
                return new_blocks

            total_tokens = len(alive_blocks) * self.block_size
            target_keep_tokens = int(math.ceil(total_tokens * ratio))
            target_keep_blocks = max(1, (target_keep_tokens + self.block_size - 1) // self.block_size)

            if len(alive_blocks) > target_keep_blocks:
                blocks_to_evict_count = len(alive_blocks) - target_keep_blocks
                blocks_to_free = alive_blocks[:blocks_to_evict_count]
                self.block_pool.free_blocks(blocks_to_free)

                new_block_list = alive_blocks[-target_keep_blocks:]
                while len(new_block_list) < len(blocks):
                    new_block_list.append(null_block)
                self.req_to_blocks[request_id] = new_block_list

                stats = FullAttentionManager._crelay_eviction_stats
                stats["blocks_freed"] += blocks_to_evict_count

            return new_blocks

    def _h2o_free(self, request_id: str):
        if hasattr(self, '_crelay_h2o_state'):
            self._crelay_h2o_state.pop(request_id, None)

        if hasattr(self, '_crelay_eviction_stats'):
            stats = self._crelay_eviction_stats
            if verbose and stats.get("eviction_calls", 0) % 50 == 0:
                print(
                    f"[H2O-STATS] prefills={stats.get('prefill_selections', 0)} "
                    f"decode_evictions={stats.get('decode_evictions', 0)} "
                    f"blocks_freed={stats.get('blocks_freed', 0)}"
                )

        return _orig_free(self, request_id)

    FullAttentionManager.allocate_new_blocks = _h2o_allocate_new_blocks
    FullAttentionManager.free = _h2o_free
    FullAttentionManager._crelay_ts_patched = True

    print(f"[CRELAY][TS] Patch installed (strategy={strategy}, one-shot HH + sliding recent)")
    if strategy == "h2o_heavy_hitter":
        params = _get_h2o_params_from_env()
        if params["mode"] == "ratio":
            print(f"[CRELAY][TS] H2O config: mode=ratio "
                  f"hh_ratio={params['hh_ratio']} recent_ratio={params['recent_ratio']}")
        else:
            print(f"[CRELAY][TS] H2O config: mode=absolute "
                  f"hh_size={params['hh_size']} recent_size={params['recent_size']}")
        print(f"[CRELAY][TS] Per-call debug: {'ON' if debug_every_call else 'OFF (every 10th)'}")


__all__ = ["install_token_sparsity_patch"]