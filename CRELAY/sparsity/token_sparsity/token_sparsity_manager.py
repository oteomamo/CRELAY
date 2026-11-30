import torch
from typing import List, Dict, Optional, Tuple, Set, Literal
from dataclasses import dataclass
from collections import defaultdict
from enum import Enum


class TokenSelectionStrategy(Enum):
    RECENT = "recent"
    ATTENTION_SCORE = "attention_score"
    SLIDING_WINDOW = "sliding_window"
    SINK_PLUS_RECENT = "sink_plus_recent"
    IMPORTANCE_BASED = "importance_based"
    ADAPTIVE = "adaptive"
    H2O_HEAVY_HITTER = "h2o_heavy_hitter"


@dataclass
class TokenSparsityConfig:
    selection_strategy: TokenSelectionStrategy = TokenSelectionStrategy.RECENT
    
    gpu_token_ratio: float = 0.2
    
    sink_tokens: int = 4
    window_size: int = 512
    importance_decay: float = 0.95
    
    hh_size: int = 256
    recent_size: int = 256
    
    enable_cpu_offload: bool = True
    cpu_cache_size_gb: float = 4.0
    prefetch_enabled: bool = True
    prefetch_lookahead: int = 5
    
    batch_offload: bool = True
    async_transfer: bool = True
    pin_memory: bool = True
    
    per_layer_ratios: Optional[List[float]] = None
    per_layer_hh_size: Optional[List[int]] = None
    per_layer_recent_size: Optional[List[int]] = None


@dataclass
class TokenCacheEntry:
    layer_idx: int
    token_position: int
    kv_data: torch.Tensor
    importance_score: float = 0.0
    last_access_step: int = 0
    location: Literal["gpu", "cpu", "evicted"] = "gpu"
    
    request_id: str = ""
    sequence_position: int = 0


class CPUKVCache:
    def __init__(self, config: TokenSparsityConfig):
        self.config = config
        
        self.cache: Dict[str, Dict[int, Dict[int, torch.Tensor]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        
        self.current_size_bytes = 0
        self.max_size_bytes = int(config.cpu_cache_size_gb * 1024**3)
        
        self.importance_scores: Dict[str, Dict[int, Dict[int, float]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        
    def store(
        self,
        request_id: str,
        layer_idx: int,
        position: int,
        kv_tensor: torch.Tensor,
        importance: float = 0.0
    ) -> bool:
        tensor_bytes = kv_tensor.element_size() * kv_tensor.nelement()
        
        while self.current_size_bytes + tensor_bytes > self.max_size_bytes:
            if not self._evict_least_important():
                return False
        
        cpu_tensor = kv_tensor.cpu()
        
        self.cache[request_id][layer_idx][position] = cpu_tensor
        self.importance_scores[request_id][layer_idx][position] = importance
        self.current_size_bytes += tensor_bytes
        
        return True
    
    def retrieve(
        self,
        request_id: str,
        layer_idx: int,
        position: int,
        device: torch.device
    ) -> Optional[torch.Tensor]:
        if request_id not in self.cache:
            return None
        if layer_idx not in self.cache[request_id]:
            return None
        if position not in self.cache[request_id][layer_idx]:
            return None
        
        cpu_tensor = self.cache[request_id][layer_idx][position]
        
        if self.config.async_transfer:
            gpu_tensor = cpu_tensor.to(device, non_blocking=True)
        else:
            gpu_tensor = cpu_tensor.to(device)
        
        return gpu_tensor
    
    def batch_retrieve(
        self,
        request_id: str,
        layer_idx: int,
        positions: List[int],
        device: torch.device
    ) -> Dict[int, torch.Tensor]:
        result = {}
        
        if request_id not in self.cache or layer_idx not in self.cache[request_id]:
            return result
        
        tensors_to_transfer = []
        positions_found = []
        
        for pos in positions:
            if pos in self.cache[request_id][layer_idx]:
                tensors_to_transfer.append(self.cache[request_id][layer_idx][pos])
                positions_found.append(pos)
        
        if not tensors_to_transfer:
            return result
        
        if self.config.async_transfer:
            gpu_tensors = [t.to(device, non_blocking=True) for t in tensors_to_transfer]
        else:
            gpu_tensors = [t.to(device) for t in tensors_to_transfer]
        
        for pos, tensor in zip(positions_found, gpu_tensors):
            result[pos] = tensor
        
        return result
    
    def _evict_least_important(self) -> bool:
        min_importance = float('inf')
        evict_key = None
        
        for req_id in self.importance_scores:
            for layer_idx in self.importance_scores[req_id]:
                for pos, importance in self.importance_scores[req_id][layer_idx].items():
                    if importance < min_importance:
                        min_importance = importance
                        evict_key = (req_id, layer_idx, pos)
        
        if evict_key is None:
            return False
        
        req_id, layer_idx, pos = evict_key
        
        tensor = self.cache[req_id][layer_idx].pop(pos)
        del self.importance_scores[req_id][layer_idx][pos]
        
        tensor_bytes = tensor.element_size() * tensor.nelement()
        self.current_size_bytes -= tensor_bytes
        
        return True
    
    def remove_request(self, request_id: str):
        if request_id in self.cache:
            for layer_idx in self.cache[request_id]:
                for pos, tensor in self.cache[request_id][layer_idx].items():
                    tensor_bytes = tensor.element_size() * tensor.nelement()
                    self.current_size_bytes -= tensor_bytes
            
            del self.cache[request_id]
            del self.importance_scores[request_id]
    
    def get_stats(self) -> Dict:
        total_entries = sum(
            sum(len(self.cache[req][layer]) for layer in self.cache[req])
            for req in self.cache
        )
        
        return {
            "total_entries": total_entries,
            "size_mb": self.current_size_bytes / (1024**2),
            "capacity_mb": self.max_size_bytes / (1024**2),
            "utilization": self.current_size_bytes / self.max_size_bytes if self.max_size_bytes > 0 else 0.0
        }


class TokenSelectionPolicy:
    @staticmethod
    def select_recent(
        num_tokens: int,
        target_count: int,
        current_step: int
    ) -> Set[int]:
        if target_count >= num_tokens:
            return set(range(num_tokens))
        
        start_idx = max(0, num_tokens - target_count)
        return set(range(start_idx, num_tokens))
    
    @staticmethod
    def select_sink_plus_recent(
        num_tokens: int,
        target_count: int,
        sink_tokens: int,
        current_step: int
    ) -> Set[int]:
        if target_count >= num_tokens:
            return set(range(num_tokens))
        
        selected = set()
        
        sink_count = min(sink_tokens, num_tokens, target_count)
        selected.update(range(sink_count))
        
        remaining = target_count - sink_count
        if remaining > 0:
            start_idx = max(sink_count, num_tokens - remaining)
            selected.update(range(start_idx, num_tokens))
        
        return selected
    
    @staticmethod
    def select_sliding_window(
        num_tokens: int,
        window_size: int,
        current_step: int
    ) -> Set[int]:
        if window_size >= num_tokens:
            return set(range(num_tokens))
        
        start_idx = max(0, num_tokens - window_size)
        return set(range(start_idx, num_tokens))
    
    @staticmethod
    def select_by_attention(
        num_tokens: int,
        target_count: int,
        attention_scores: torch.Tensor,
        sink_tokens: int = 4
    ) -> Set[int]:
        if target_count >= num_tokens:
            return set(range(num_tokens))
        
        selected = set()
        
        sink_count = min(sink_tokens, num_tokens, target_count)
        selected.update(range(sink_count))
        
        remaining = target_count - sink_count
        if remaining > 0 and len(attention_scores) > sink_count:
            non_sink_scores = attention_scores[sink_count:]
            
            _, top_indices = torch.topk(non_sink_scores, min(remaining, len(non_sink_scores)))
            
            selected.update((idx.item() + sink_count) for idx in top_indices)
        
        return selected
    
    @staticmethod
    def select_h2o_heavy_hitter(
        num_tokens: int,
        hh_size: int,
        recent_size: int,
        importance_history: Dict[int, float],
    ) -> Set[int]:
        if num_tokens <= hh_size + recent_size:
            return set(range(num_tokens))

        selected = set()

        recent_start = max(0, num_tokens - recent_size)
        selected.update(range(recent_start, num_tokens))

        hh_candidate_positions = list(range(0, recent_start))
        if hh_candidate_positions and hh_size > 0:
            candidate_scores = [
                (pos, importance_history.get(pos, 0.0))
                for pos in hh_candidate_positions
            ]
            candidate_scores.sort(key=lambda x: x[1], reverse=True)
            num_hh_to_keep = min(hh_size, len(candidate_scores))
            heavy_hitter_positions = {pos for pos, _ in candidate_scores[:num_hh_to_keep]}
            selected.update(heavy_hitter_positions)

        return selected
    
    @staticmethod
    def select_importance_based(
        num_tokens: int,
        target_count: int,
        importance_history: Dict[int, float],
        decay_factor: float = 0.95
    ) -> Set[int]:
        if target_count >= num_tokens:
            return set(range(num_tokens))
        
        if not importance_history:
            return TokenSelectionPolicy.select_recent(num_tokens, target_count, 0)
        
        scored_tokens = []
        for pos in range(num_tokens):
            importance = importance_history.get(pos, 0.0)
            age_decay = decay_factor ** (num_tokens - pos - 1)
            final_score = importance * age_decay
            scored_tokens.append((pos, final_score))
        
        scored_tokens.sort(key=lambda x: x[1], reverse=True)
        selected = set(pos for pos, _ in scored_tokens[:target_count])
        
        return selected


class TokenSparsityManager:
    def __init__(self, config: TokenSparsityConfig, num_layers: int, device: torch.device):
        self.config = config
        self.num_layers = num_layers
        self.device = device
        
        self.cpu_cache = CPUKVCache(config) if config.enable_cpu_offload else None
        
        self.gpu_tokens: Dict[str, Dict[int, Set[int]]] = defaultdict(lambda: defaultdict(set))
        
        self.importance_history: Dict[str, Dict[int, Dict[int, float]]] = defaultdict(
            lambda: defaultdict(dict)
        )
        
        self.current_step: Dict[str, int] = defaultdict(int)
        
        self.prefetch_queue: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        
        self.stats = {
            "total_offloads": 0,
            "total_restores": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "prefetch_hits": 0,
            "h2o_evictions": 0,
        }
    
    def update_importance(
        self,
        request_id: str,
        layer_idx: int,
        attention_scores: torch.Tensor
    ):
        if attention_scores.dim() > 1:
            attention_scores = attention_scores.mean(dim=tuple(range(attention_scores.dim() - 1)))
        
        strategy = self.config.selection_strategy
        
        if strategy == TokenSelectionStrategy.H2O_HEAVY_HITTER:
            for pos, score in enumerate(attention_scores.tolist()):
                current = self.importance_history[request_id][layer_idx].get(pos, 0.0)
                self.importance_history[request_id][layer_idx][pos] = current + abs(score)
        else:
            decay_factor = self.config.importance_decay
            for pos, score in enumerate(attention_scores.tolist()):
                current = self.importance_history[request_id][layer_idx].get(pos, 0.0)
                self.importance_history[request_id][layer_idx][pos] = \
                    decay_factor * current + (1.0 - decay_factor) * abs(score)
    
    def select_tokens_for_layer(
        self,
        request_id: str,
        layer_idx: int,
        num_tokens: int,
        attention_scores: Optional[torch.Tensor] = None
    ) -> Set[int]:
        if (self.config.per_layer_hh_size and layer_idx < len(self.config.per_layer_hh_size)):
            hh_size = self.config.per_layer_hh_size[layer_idx]
        else:
            hh_size = self.config.hh_size
        
        if (self.config.per_layer_recent_size and layer_idx < len(self.config.per_layer_recent_size)):
            recent_size = self.config.per_layer_recent_size[layer_idx]
        else:
            recent_size = self.config.recent_size
        
        if self.config.selection_strategy != TokenSelectionStrategy.H2O_HEAVY_HITTER:
            if self.config.per_layer_ratios and layer_idx < len(self.config.per_layer_ratios):
                ratio = self.config.per_layer_ratios[layer_idx]
            else:
                ratio = self.config.gpu_token_ratio
            
            target_count = max(1, int(num_tokens * ratio))
        else:
            target_count = hh_size + recent_size
        
        strategy = self.config.selection_strategy
        
        if strategy == TokenSelectionStrategy.RECENT:
            selected = TokenSelectionPolicy.select_recent(
                num_tokens, target_count, self.current_step[request_id]
            )
        
        elif strategy == TokenSelectionStrategy.SINK_PLUS_RECENT:
            selected = TokenSelectionPolicy.select_sink_plus_recent(
                num_tokens, target_count, self.config.sink_tokens,
                self.current_step[request_id]
            )
        
        elif strategy == TokenSelectionStrategy.SLIDING_WINDOW:
            selected = TokenSelectionPolicy.select_sliding_window(
                num_tokens, self.config.window_size, self.current_step[request_id]
            )
        
        elif strategy == TokenSelectionStrategy.ATTENTION_SCORE:
            if attention_scores is not None:
                selected = TokenSelectionPolicy.select_by_attention(
                    num_tokens, target_count, attention_scores, self.config.sink_tokens
                )
            else:
                selected = TokenSelectionPolicy.select_recent(
                    num_tokens, target_count, self.current_step[request_id]
                )
        
        elif strategy == TokenSelectionStrategy.IMPORTANCE_BASED:
            selected = TokenSelectionPolicy.select_importance_based(
                num_tokens, target_count,
                self.importance_history[request_id][layer_idx],
                self.config.importance_decay
            )
        
        elif strategy == TokenSelectionStrategy.H2O_HEAVY_HITTER:
            selected = TokenSelectionPolicy.select_h2o_heavy_hitter(
                num_tokens=num_tokens,
                hh_size=hh_size,
                recent_size=recent_size,
                importance_history=self.importance_history[request_id][layer_idx],
            )
        
        else:
            if attention_scores is not None:
                selected = TokenSelectionPolicy.select_by_attention(
                    num_tokens, target_count, attention_scores, self.config.sink_tokens
                )
            else:
                selected = TokenSelectionPolicy.select_sink_plus_recent(
                    num_tokens, target_count, self.config.sink_tokens,
                    self.current_step[request_id]
                )
        
        return selected
    
    def manage_kv_cache(
        self,
        request_id: str,
        layer_idx: int,
        kv_cache: torch.Tensor,
        attention_scores: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        num_tokens = kv_cache.shape[2]
        
        if attention_scores is not None:
            self.update_importance(request_id, layer_idx, attention_scores)
        
        selected_tokens = self.select_tokens_for_layer(
            request_id, layer_idx, num_tokens, attention_scores
        )
        
        current_gpu_tokens = self.gpu_tokens[request_id][layer_idx]
        
        to_offload = current_gpu_tokens - selected_tokens
        to_restore = selected_tokens - current_gpu_tokens
        
        if to_offload and self.cpu_cache is not None:
            self._offload_tokens(request_id, layer_idx, kv_cache, to_offload)
        
        if to_restore and self.cpu_cache is not None:
            kv_cache = self._restore_tokens(request_id, layer_idx, kv_cache, to_restore)
        
        self.gpu_tokens[request_id][layer_idx] = selected_tokens
        
        if self.config.prefetch_enabled:
            self._schedule_prefetch(request_id, layer_idx, num_tokens)
        
        self.current_step[request_id] += 1
        
        return kv_cache
    
    def _offload_tokens(
        self,
        request_id: str,
        layer_idx: int,
        kv_cache: torch.Tensor,
        token_positions: Set[int]
    ):
        if not self.config.enable_cpu_offload:
            return
        
        if self.config.batch_offload:
            positions_list = list(token_positions)
            for pos in positions_list:
                kv_token = kv_cache[:, :, pos, :].clone()
                
                importance = self.importance_history[request_id][layer_idx].get(pos, 0.0)
                
                success = self.cpu_cache.store(request_id, layer_idx, pos, kv_token, importance)
                if success:
                    self.stats["total_offloads"] += 1
        else:
            for pos in token_positions:
                kv_token = kv_cache[:, :, pos, :].clone()
                importance = self.importance_history[request_id][layer_idx].get(pos, 0.0)
                success = self.cpu_cache.store(request_id, layer_idx, pos, kv_token, importance)
                if success:
                    self.stats["total_offloads"] += 1
    
    def _restore_tokens(
        self,
        request_id: str,
        layer_idx: int,
        kv_cache: torch.Tensor,
        token_positions: Set[int]
    ) -> torch.Tensor:
        if not self.config.enable_cpu_offload:
            return kv_cache
        
        if self.config.batch_offload:
            restored = self.cpu_cache.batch_retrieve(
                request_id, layer_idx, list(token_positions), self.device
            )
            
            for pos, kv_token in restored.items():
                kv_cache[:, :, pos, :] = kv_token
                self.stats["total_restores"] += 1
                self.stats["cache_hits"] += 1
            
            misses = len(token_positions) - len(restored)
            self.stats["cache_misses"] += misses
        else:
            for pos in token_positions:
                kv_token = self.cpu_cache.retrieve(request_id, layer_idx, pos, self.device)
                if kv_token is not None:
                    kv_cache[:, :, pos, :] = kv_token
                    self.stats["total_restores"] += 1
                    self.stats["cache_hits"] += 1
                else:
                    self.stats["cache_misses"] += 1
        
        return kv_cache
    
    def _schedule_prefetch(self, request_id: str, layer_idx: int, num_tokens: int):
        if self.config.selection_strategy == TokenSelectionStrategy.SLIDING_WINDOW:
            window_start = max(0, num_tokens - self.config.window_size + self.config.prefetch_lookahead)
            window_end = num_tokens + self.config.prefetch_lookahead
            
            for pos in range(window_start, min(window_end, num_tokens)):
                if pos not in self.gpu_tokens[request_id][layer_idx]:
                    self.prefetch_queue[request_id].append((layer_idx, pos))
    
    def free_request(self, request_id: str):
        if request_id in self.gpu_tokens:
            del self.gpu_tokens[request_id]
        
        if request_id in self.importance_history:
            del self.importance_history[request_id]
        
        if request_id in self.current_step:
            del self.current_step[request_id]
        
        if request_id in self.prefetch_queue:
            del self.prefetch_queue[request_id]
        
        if self.cpu_cache:
            self.cpu_cache.remove_request(request_id)
    
    def get_statistics(self) -> Dict:
        result = dict(self.stats)
        
        if self.cpu_cache:
            result["cpu_cache"] = self.cpu_cache.get_stats()
        
        total_tokens = sum(
            sum(len(tokens) for tokens in layers.values())
            for layers in self.gpu_tokens.values()
        )
        result["total_gpu_tokens"] = total_tokens
        
        if self.config.selection_strategy == TokenSelectionStrategy.H2O_HEAVY_HITTER:
            result["h2o_config"] = {
                "hh_size": self.config.hh_size,
                "recent_size": self.config.recent_size,
            }
        
        return result
    
    def reset_statistics(self):
        self.stats = {
            "total_offloads": 0,
            "total_restores": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "prefetch_hits": 0,
            "h2o_evictions": 0,
        }