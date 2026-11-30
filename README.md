# CRELAY

KV-cache compression for LLM inference, built around
[vLLM](https://github.com/vllm-project/vllm).

CRELAY reduces the memory cost of attention along two orthogonal axes:

| Axis | What it does |
|---|---|
| **Head merge** (primary) | Clusters a layer's KV heads by attention-pattern similarity, averages each cluster into a single head, and permanently shrinks `num_kv_heads` so vLLM's allocator provisions a smaller KV cache. |
| **Token sparsity** (secondary) | Evicts or masks tokens along the sequence axis — H2O heavy-hitter, Recent (drop-the-oldest) and SnapKV policies, used to show that the two axes compose (`reproduce/table3.py`). |

The two act on orthogonal axes: head merge on the head axis, token sparsity on the sequence
axis.

---

## Requirements

- Linux with an NVIDIA GPU of compute capability 8.0 or newer (Ampere or later): the scripts
  under `reproduce/` and every bfloat16 checkpoint are served in bfloat16, which vLLM does not
  run on older GPUs (see also [Calibration dtype](CRELAY/README.md#calibration-dtype))
- Python 3.11, the tested version (the pinned requirements need 3.11 to 3.13)
- A C compiler (gcc or clang) on `PATH` and, with a Linux distribution's Python, its
  development headers (e.g. `python3.11-dev`): Triton compiles a small launcher the first time
  a kernel runs

## Install

One command builds the complete environment — Python 3.11, vLLM 0.11.0, lm-eval and
CRELAY itself. Run it from the repository root:

```sh
conda env create -f environment.yml
conda activate CRELAY
```

Without conda, in a Python 3.11 environment:

```sh
pip install -r requirements.txt   # the exact tested versions
pip install -e .
```

Check the result:

```sh
python -c "import vllm, lm_eval.models.vllm_causallms, CRELAY.cli.vllm_hm; print(vllm.__version__)"   # 0.11.0
```

| File | What it holds |
|---|---|
| `requirements.txt` | Pinned versions of the tested stack's direct dependencies: vLLM, torch, transformers, lm-eval and the rest. |
| `pyproject.toml` | The packages CRELAY needs, with only vLLM pinned. `pip install -e .` on its own resolves the newest compatible versions. |
| `environment.yml` | The conda environment: Python 3.11, then both of the above. |

`vllm==0.11.0` is pinned because the worker patch is written against that version's
internals. `lm-eval` supplies every benchmark task and the calibration prompts: accuracy runs
(`--evaluate`, `--lmeval-task`) and the scripts under `reproduce/` do not start without it.
Gated checkpoints (Llama, Gemma) need `huggingface-cli login` once.

> **vLLM is never forked or patched on disk.** CRELAY rewrites two vLLM methods *in memory*,
> inside the worker process, at the last safe moment. Nothing under your `vllm` install is
> modified.

---

## Quick start

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id meta-llama/Llama-2-7b-hf \
  --lmeval-task piqa --evaluate \
  --max-batch 32 --gpu-mem-util 0.90 \
  --hm-enable --hm-dynamic --hm-dynamic-prompts 5 \
  --hm-dynamic-layers "[20,31]" --hm-dynamic-strategy median_k \
  --hm-dynamic-methods "elbow,silhouette,sim" --hm-target-reduction 0.25
```

`VLLM_ATTENTION_BACKEND=TRITON_ATTN` is **mandatory** whenever head merge is enabled — see
[The Triton requirement](CRELAY/README.md#the-triton-requirement).

Everything runs through the one entry point, `CRELAY/cli/vllm_hm.py`, except the paper's
tables, which the scripts under `reproduce/` regenerate (see
[Reproducing the paper's tables](#reproducing-the-papers-tables)). The modules under
`sparsity/` are libraries they orchestrate.

[`CRELAY/README.md`](CRELAY/README.md) explains how the merge reaches vLLM's workers and
lists the caveats: calibration dtype, hybrid-attention models, achieved versus requested
reduction.

---

## Supported models

Head merge needs a per-architecture wrapper, because each attention class lays out its
Q/K/V projections differently. Five families are listed below, each dispatched by class in
`sparsity/head_merge/vllm_worker_init.py`. **An architecture with no wrapper
raises** — it does not run unmerged under a merged label:

| Family | vLLM attention class | Layout | Notes |
|---|---|---|---|
| **Llama** 2 / 3.x, Mistral, Ministral, Yi | `LlamaAttention` | fused `qkv_proj` (separate `q_proj` / `k_proj` / `v_proj` on the HuggingFace side) | The reference path. Llama-2 is MHA, Llama-3.x is GQA — same flags either way. Ministral mixes sliding and full attention, so the [hybrid-attention](CRELAY/README.md#hybrid-and-sliding-attention-models) caveat applies. |
| **Gemma-3** | `Gemma3Attention` | fused `qkv_proj` + per-head `q_norm` / `k_norm` | Merge order is norm → rotary → merge. Both the [dtype](CRELAY/README.md#calibration-dtype) and [hybrid-attention](CRELAY/README.md#hybrid-and-sliding-attention-models) caveats apply. |
| **Qwen2 / Qwen2.5** | `Qwen2Attention` | fused `qkv_proj`, no `q_norm` | Qwen2.5 carries a bias on `qkv_proj`; the wrapper accounts for it. |
| **Qwen3** | `Qwen3Attention` | fused `qkv_proj` **with** per-head `q_norm` / `k_norm` | Needs its own wrapper rather than reusing Qwen2's, because the norm changes the merge order. |
| **Falcon** | `FalconAttention` | fused `query_key_value`, interleaved `[H_kv, groups+2, head_dim]` | Interleaved layout, not a plain concatenation. |

On the HuggingFace side (used for calibration), `online_heads.py` locates the Q and K
projections with a ladder checked in a deliberate order: Gemma-3 by class name, then fused
`query_key_value` layouts, then a fused `qkv_proj` without `q_norm`, then separate `q_proj` /
`k_proj`. When a layer carries per-head `q_norm` / `k_norm` (Gemma-3, Qwen3), they are applied
before the heads are compared. Getting that order wrong mis-clusters the model silently rather
than raising.

MHA vs GQA is derived once, as `H_kv < H_q`, and threaded through clustering, the target
selection and the worker patch. **There is no GQA-specific entry point** — you pass the same
flags regardless.

### Adding a new architecture

1. Add the import and class to the `mods` table at the top of `vllm_worker_init.py`.
2. Write a `_mk_wrappers_<family>` builder modelled on the closest existing one. If the model
   has `q_norm` / `k_norm`, copy Gemma-3 or Qwen3, not Llama — the merge must happen after
   the per-head norm and after rotary.
3. Add the corresponding attribute check to the detection ladder in `online_heads.py`,
   ordered so a more specific signature is tested before a more general one.
4. Verify against the upstream model file for the vLLM version you run.
5. Until a wrapper exists, the engine refuses to start rather than serve the architecture
   unmerged — `sparsity/head_merge/verify.py` checks the constructed model after vLLM loads it,
   not the imports.

---

## Repository layout

```
CRELAY/
  README.md                 how it works, and the caveats
  cli/vllm_hm.py            the entry point — orchestrates the whole pipeline
  cli/hm_eval.py            evaluation helpers used by the entry point
  sparsity/head_merge/      calibration, clustering, K selection, the vLLM worker
                            patch, and the arbitrary-K Triton attention kernel
    merge_core.py           engine-neutral merge geometry
  sparsity/token_sparsity/  H2O, SnapKV and ratio-based token eviction
  config/                   cached cluster plans, keyed by model and task (created on first use)
reproduce/                  table2.py, table3.py, table4.py (shared code in common.py) —
                            regenerate the paper's Tables 2-4; each prints its options
                            with --help
```

### Where to look first

| Question | File |
|---|---|
| Calibration dtype and placement | `sparsity/head_merge/utils.py` |
| Feature construction, architecture detection | `sparsity/head_merge/online_heads.py` |
| K selection and the vote | `sparsity/head_merge/dynamic_heads.py`, `feature_vote.py` |
| Config cache keys | `sparsity/head_merge/config_cache.py` |
| The worker patch, tensor parallelism | `sparsity/head_merge/vllm_worker_init.py` |
| The attention kernel | `sparsity/head_merge/triton_hm_attention.py`, routed by `hm_attention_patch.py` |
| Engine-neutral merge geometry | `sparsity/head_merge/merge_core.py` |

---

## Reproducing the paper's tables

`reproduce/table2.py`, `table3.py` and `table4.py` regenerate Tables 2, 3 and 4 of the paper
from the library alone. Each one calibrates, builds the merge plans, evaluates and prints its
table. With no options it runs the whole table; its options select single cells:

```sh
python reproduce/table2.py --models llama3.1-8b --settings baseline,25 --tasks rte
python reproduce/table3.py --models qwen3-8b --arms crelay --evictions none --tasks niah --lengths 2048
```

Output goes to `runs/tableN/` in the repository: the table as `tableN.md` and `tableN.csv`,
every measured cell in `results.jsonl`, and one log per job under `logs/`. A rerun reuses the
cells that are already measured.

---

## More examples

**Throughput, all layers, GQA model**

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id meta-llama/Llama-3.1-8B \
  --data prompts.json \
  --limit 2000 --max-batch 512 --gpu-mem-util 0.90 \
  --hm-enable --hm-dynamic --hm-dynamic-prompts 5 \
  --hm-dynamic-layers "[0,31]" --hm-dynamic-strategy median_k \
  --hm-dynamic-methods "elbow,silhouette,sim" --hm-target-reduction 0.25
```

`--data` takes a JSON list of requests, each an object with a `prompt` and a
`max_new_tokens`.

**Head merge composed with H2O token eviction**

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id meta-llama/Llama-2-7b-hf \
  --data prompts.json \
  --limit 2000 --max-batch 512 --gpu-mem-util 0.90 \
  --hm-enable --hm-dynamic --hm-dynamic-prompts 5 \
  --hm-dynamic-layers "[0,31]" --hm-dynamic-strategy median_k \
  --hm-dynamic-methods "elbow,silhouette,sim" --hm-target-reduction 0.25 \
  --token-strategy h2o_heavy_hitter --hh-ratio 0.4 --recent-ratio 0.4
```

**Gemma-3, with the model length pinned so the cache fits**

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id google/gemma-3-12b-pt \
  --lmeval-task piqa --evaluate \
  --max-batch 32 --gpu-mem-util 0.90 --max-model-len 8192 \
  --hm-enable --hm-dynamic --hm-dynamic-prompts 5 \
  --hm-dynamic-layers "[0,47]" --hm-dynamic-strategy median_k \
  --hm-dynamic-methods "elbow,silhouette,sim" --hm-target-reduction 0.25
```

**Tensor-parallel run**

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id Qwen/Qwen3-8B --tp 2 \
  --lmeval-task piqa --evaluate \
  --max-batch 32 --gpu-mem-util 0.90 \
  --hm-enable --hm-dynamic --hm-dynamic-prompts 5 \
  --hm-dynamic-layers "[0,35]" --hm-dynamic-strategy median_k \
  --hm-dynamic-methods "elbow,silhouette,sim" --hm-target-reduction 0.25
```

**Baseline** — drop `--hm-enable` and every `--hm-*` flag; keep the data source and mode.
