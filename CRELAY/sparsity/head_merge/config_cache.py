import json
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Set
from dataclasses import dataclass, asdict
import shutil


@dataclass
class ConfigMetadata:
    model_id: str
    dataset: str
    n_layers: int
    layers_clustered: List[int]
    H_q: int
    H_kv: int
    methods: List[str]
    strategy: str
    num_prompts: int
    timestamp: str
    tp_size: int = 1
    calib_dtype: str = "unknown"
    cluster_mode: str = "feature"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> 'ConfigMetadata':
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def _find_project_root() -> Path:
    here = Path(__file__).resolve()
    project_root = here.parent.parent.parent.parent
    
    if (project_root / "CRELAY").is_dir():
        return project_root
    
    cwd = Path.cwd()
    for p in [cwd] + list(cwd.parents):
        if (p / "CRELAY").is_dir():
            return p
    
    return cwd


class ConfigCache:
    def __init__(self, base_dir: Optional[str] = None):
        if base_dir is not None:
            p = Path(base_dir)
            if p.is_absolute():
                self.base_dir = p
            else:
                self.base_dir = _find_project_root() / base_dir
        else:
            self.base_dir = _find_project_root() / "CRELAY" / "config"
        
        self.base_dir = self.base_dir.resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
    
    def _sanitize_name(self, name: str) -> str:
        safe = name.replace("/", "_").replace("-", "_").replace(".", "_")
        safe = "".join(c if c.isalnum() or c == "_" else "" for c in safe)
        return safe.lower()
    
    def _get_cache_dir(self, model_id: str, dataset: str) -> Path:
        model_name = self._sanitize_name(model_id.split("/")[-1])
        dataset_name = self._sanitize_name(dataset)
        cache_name = f"{model_name}_{dataset_name}"
        return self.base_dir / cache_name
    
    def _get_metadata_file(self, cache_dir: Path) -> Path:
        return cache_dir / "metadata.json"
    
    def _get_layer_file(self, cache_dir: Path, layer_idx: int) -> Path:
        return cache_dir / f"layer_{layer_idx}_out_cluster.json"
    
    def _get_per_layer_k_file(self, cache_dir: Path) -> Path:
        return cache_dir / "per_layer_k.json"
    
    def _layers_set(self, layers: List[int]) -> Set[int]:
        return set(layers)
    
    def _is_subset(self, requested_layers: List[int], cached_layers: List[int]) -> bool:
        return self._layers_set(requested_layers).issubset(self._layers_set(cached_layers))
    
    def _is_compatible(self, 
                      metadata: ConfigMetadata,
                      model_id: str,
                      H_q: int,
                      H_kv: int,
                      methods: List[str],
                      strategy: str,
                      tp_size: int = 1,
                      calib_dtype: Optional[str] = None) -> bool:
        if metadata.model_id != model_id:
            return False
        if metadata.H_q != H_q or metadata.H_kv != H_kv:
            return False
        if set(metadata.methods) != set(methods):
            return False
        if metadata.strategy != strategy:
            return False
        if int(getattr(metadata, "tp_size", 1)) != int(tp_size):
            print(f"[ConfigCache] Cache MISS: cached tp_size="
                  f"{getattr(metadata, 'tp_size', 1)} != requested {tp_size}; "
                  f"TP changes which cluster partitions are legal")
            return False
        cached_cm = str(getattr(metadata, "cluster_mode", "feature"))
        if cached_cm != "feature":
            print(f"[ConfigCache] Cache MISS: cached cluster_mode={cached_cm}; "
                  f"only 'feature' entries are served (the error objective "
                  f"was removed)")
            return False
        if calib_dtype is not None:
            cached_dt = str(getattr(metadata, "calib_dtype", "unknown"))
            if cached_dt == "unknown":
                print(f"[ConfigCache] ⚠️  cached calib_dtype is unrecorded "
                      f"(legacy entry); serving it for a {calib_dtype} run. "
                      f"Regenerate with force_regenerate=True if this run is "
                      f"being compared against a dtype-matched baseline.")
            elif cached_dt != str(calib_dtype):
                print(f"[ConfigCache] Cache MISS: cached calib_dtype={cached_dt} "
                      f"!= requested {calib_dtype}")
                return False
        return True
    
    def check_cache(self,
                   model_id: str,
                   dataset: str,
                   requested_layers: List[int],
                   H_q: int,
                   H_kv: int,
                   methods: List[str],
                   strategy: str,
                   tp_size: int = 1,
                   calib_dtype: Optional[str] = None) -> Optional[Tuple[str, ConfigMetadata]]:
        cache_dir = self._get_cache_dir(model_id, dataset)
        metadata_file = self._get_metadata_file(cache_dir)
        
        if not metadata_file.exists():
            print(f"[ConfigCache] No cache found for {model_id} + {dataset}")
            return None
        
        with open(metadata_file, 'r') as f:
            metadata = ConfigMetadata.from_dict(json.load(f))
        
        print(f"[ConfigCache] Found existing cache: {cache_dir}")
        print(f"[ConfigCache]   Cached layers: {sorted(metadata.layers_clustered)}")
        print(f"[ConfigCache]   Requested layers: {sorted(requested_layers)}")
        
        if not self._is_compatible(metadata, model_id, H_q, H_kv, methods, strategy,
                                   tp_size=tp_size, calib_dtype=calib_dtype):
            print(f"[ConfigCache] ❌ Cache incompatible (model/arch/methods mismatch)")
            return None
        
        if not self._is_subset(requested_layers, metadata.layers_clustered):
            missing = self._layers_set(requested_layers) - self._layers_set(metadata.layers_clustered)
            print(f"[ConfigCache] ❌ Cache incomplete, missing layers: {sorted(missing)}")
            return None
        
        for layer_idx in requested_layers:
            layer_file = self._get_layer_file(cache_dir, layer_idx)
            if not layer_file.exists():
                print(f"[ConfigCache] ❌ Missing cluster file for layer {layer_idx}")
                return None
        
        k_file = self._get_per_layer_k_file(cache_dir)
        if not k_file.exists():
            print(f"[ConfigCache] ❌ Missing per_layer_k.json file")
            return None
        
        print(f"[ConfigCache] ✅ Cache HIT! Reusing configuration")
        return str(cache_dir), metadata
    
    def save_config(self,
                   model_id: str,
                   dataset: str,
                   layers_clustered: List[int],
                   H_q: int,
                   H_kv: int,
                   methods: List[str],
                   strategy: str,
                   num_prompts: int,
                   per_layer_k: List[int],
                   per_layer_clusters: Dict[int, list],
                   n_layers: int,
                   overwrite: bool = False,
                   tp_size: int = 1,
                   calib_dtype: Optional[str] = None) -> str:
        cache_dir = self._get_cache_dir(model_id, dataset)
        metadata_file = self._get_metadata_file(cache_dir)
        
        should_save = True
        if metadata_file.exists() and not overwrite:
            with open(metadata_file, 'r') as f:
                existing = ConfigMetadata.from_dict(json.load(f))

            existing_set = self._layers_set(existing.layers_clustered)
            new_set = self._layers_set(layers_clustered)

            compatible = self._is_compatible(
                existing, model_id, H_q, H_kv, methods, strategy,
                tp_size=tp_size, calib_dtype=calib_dtype)

            if compatible and new_set.issubset(existing_set):
                print(f"[ConfigCache] Existing cache covers requested layers, not overwriting")
                should_save = False
            elif not compatible:
                print(f"[ConfigCache] Existing cache describes a different "
                      f"configuration; overwriting rather than serving it")
            elif not new_set.issuperset(existing_set):
                print(f"[ConfigCache] ⚠️  Warning: New config has different layers than existing")
                print(f"[ConfigCache]   Existing: {sorted(existing.layers_clustered)}")
                print(f"[ConfigCache]   New: {sorted(layers_clustered)}")
                print(f"[ConfigCache]   Overwriting with new configuration...")
        
        if not should_save:
            print(f"[ConfigCache] Using existing cache: {cache_dir}")
            return str(cache_dir)
        
        if cache_dir.exists():
            print(f"[ConfigCache] Clearing existing cache: {cache_dir}")
            shutil.rmtree(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        from datetime import datetime
        metadata = ConfigMetadata(
            model_id=model_id,
            dataset=dataset,
            n_layers=n_layers,
            layers_clustered=sorted(layers_clustered),
            H_q=H_q,
            H_kv=H_kv,
            methods=methods,
            strategy=strategy,
            num_prompts=num_prompts,
            timestamp=datetime.now().isoformat(),
            tp_size=int(tp_size),
            calib_dtype=str(calib_dtype) if calib_dtype else "unknown",
            cluster_mode="feature",
        )
        
        with open(metadata_file, 'w') as f:
            json.dump(metadata.to_dict(), f, indent=2)
        
        k_file = self._get_per_layer_k_file(cache_dir)
        with open(k_file, 'w') as f:
            json.dump(per_layer_k, f)
        
        for li in range(n_layers):
            cluster_file = self._get_layer_file(cache_dir, li)
            if li in per_layer_clusters:
                clusters = per_layer_clusters[li]
            else:
                clusters = [[i] for i in range(H_kv)]
            
            with open(cluster_file, 'w') as f:
                json.dump(clusters, f)
        
        print(f"[ConfigCache] ✅ Saved configuration to: {cache_dir}")
        print(f"[ConfigCache]   Layers clustered: {sorted(layers_clustered)}")
        print(f"[ConfigCache]   Total files: {len(list(cache_dir.glob('*.json')))}")
        
        return str(cache_dir)
    
    def list_caches(self) -> List[Tuple[str, ConfigMetadata]]:
        caches = []
        if not self.base_dir.exists():
            return caches
        
        for cache_dir in self.base_dir.iterdir():
            if not cache_dir.is_dir():
                continue
            
            metadata_file = self._get_metadata_file(cache_dir)
            if not metadata_file.exists():
                continue
            
            try:
                with open(metadata_file, 'r') as f:
                    metadata = ConfigMetadata.from_dict(json.load(f))
                caches.append((str(cache_dir), metadata))
            except Exception as e:
                print(f"[ConfigCache] Warning: Could not load {metadata_file}: {e}")
        
        return caches
    
    def clear_cache(self, model_id: Optional[str] = None,
                    dataset: Optional[str] = None):
        if model_id is None and dataset is None:
            if self.base_dir.exists():
                shutil.rmtree(self.base_dir)
                self.base_dir.mkdir(parents=True, exist_ok=True)
            print(f"[ConfigCache] Cleared all caches")
        else:
            cache_dir = self._get_cache_dir(model_id, dataset)
            if cache_dir.exists():
                shutil.rmtree(cache_dir)
                print(f"[ConfigCache] Cleared cache: {cache_dir}")
            else:
                print(f"[ConfigCache] No cache found for {model_id} + {dataset}")


def get_or_create_config(
    model_id: str,
    dataset: str,
    requested_layers: List[int],
    H_q: int,
    H_kv: int,
    n_layers: int,
    methods: List[str],
    strategy: str,
    num_prompts: int,
    generate_fn,
    force_regenerate: bool = False,
    tp_size: int = 1,
    calib_dtype: Optional[str] = None,
    base_dir: Optional[str] = None,
) -> Tuple[List[int], Dict[int, list], str]:
    cache = ConfigCache(base_dir)
    
    if not force_regenerate:
        result = cache.check_cache(
            model_id=model_id,
            dataset=dataset,
            requested_layers=requested_layers,
            H_q=H_q,
            H_kv=H_kv,
            methods=methods,
            strategy=strategy,
            tp_size=tp_size,
            calib_dtype=calib_dtype,
        )
        
        if result is not None:
            cache_dir, metadata = result
            
            k_file = Path(cache_dir) / "per_layer_k.json"
            with open(k_file, 'r') as f:
                cached_per_layer_k = json.load(f)
            
            per_layer_k = []
            for layer_idx in range(n_layers):
                if layer_idx in requested_layers:
                    per_layer_k.append(cached_per_layer_k[layer_idx])
                else:
                    per_layer_k.append(H_kv)
            
            per_layer_clusters = {}
            for layer_idx in requested_layers:
                cluster_file = Path(cache_dir) / f"layer_{layer_idx}_out_cluster.json"
                with open(cluster_file, 'r') as f:
                    per_layer_clusters[layer_idx] = json.load(f)
            
            print(f"[ConfigCache] ✅ Loaded {len(per_layer_clusters)} clustered layers from cache")
            print(f"[ConfigCache]    {n_layers - len(per_layer_clusters)} layers will use full heads ({H_kv} each)")
            return per_layer_k, per_layer_clusters, cache_dir
    
    print(f"[ConfigCache] Generating new configuration...")
    per_layer_k, per_layer_clusters = generate_fn(requested_layers)

    config_dir = cache.save_config(
        model_id=model_id,
        dataset=dataset,
        layers_clustered=requested_layers,
        H_q=H_q,
        H_kv=H_kv,
        methods=methods,
        strategy=strategy,
        num_prompts=num_prompts,
        per_layer_k=per_layer_k,
        per_layer_clusters=per_layer_clusters,
        n_layers=n_layers,
        tp_size=tp_size,
        calib_dtype=calib_dtype,
        overwrite=force_regenerate
    )

    _assert_dir_matches(config_dir, per_layer_k, per_layer_clusters,
                        requested_layers)

    return per_layer_k, per_layer_clusters, config_dir


def _assert_dir_matches(config_dir, per_layer_k, per_layer_clusters,
                        requested_layers) -> None:
    d = Path(config_dir)
    k_file = d / "per_layer_k.json"
    if not k_file.exists():
        raise RuntimeError(
            f"[ConfigCache] {d} has no per_layer_k.json; refusing to serve a "
            f"plan whose cluster directory does not describe it.")
    with open(k_file) as f:
        on_disk = json.load(f)

    for li in requested_layers:
        want_k = int(per_layer_k[li])
        got_k = int(on_disk[li]) if li < len(on_disk) else None
        if got_k != want_k:
            raise RuntimeError(
                f"[ConfigCache] layer {li}: the plan says K={want_k} but "
                f"{d}/per_layer_k.json says K={got_k}. The cluster directory "
                f"belongs to a different run. Regenerate with "
                f"force_regenerate=True, or delete {d}.")

        cf = d / f"layer_{li}_out_cluster.json"
        if not cf.exists():
            raise RuntimeError(
                f"[ConfigCache] layer {li}: {cf.name} is missing from {d} while "
                f"the plan asks for K={want_k}.")
        with open(cf) as f:
            disk_clusters = json.load(f)
        mem = per_layer_clusters.get(li)
        if mem is not None and len(disk_clusters) != len(mem):
            raise RuntimeError(
                f"[ConfigCache] layer {li}: {cf.name} holds "
                f"{len(disk_clusters)} clusters but the plan computed "
                f"{len(mem)}. The two halves of this plan come from different "
                f"computations.")