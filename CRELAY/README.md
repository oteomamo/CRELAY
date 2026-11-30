# CRELAY library

How the merge reaches a running vLLM engine, and what to watch for. Installation, a quick
start and the supported models are in the [top-level README](../README.md).

## How it works

vLLM's V1 engine runs `EngineCore` in a **spawned child process**, so the CLI cannot reach
the model object. CRELAY bridges the gap by generating a `sitecustomize.py` into
site-packages, which Python executes at interpreter startup in every new process; the child
re-reads the configuration from environment variables and installs the patches.

The generated file stays in site-packages after the run, but it does nothing unless the process
inherits a CRELAY run's environment variables, and the CLI refuses to replace a
`sitecustomize.py` it did not write. Before the engine starts, the CLI checks that a new Python
process really imports the generated file. On a Linux distribution's Python (an Ubuntu venv,
for example) the distribution's own `sitecustomize.py` takes precedence, so the run stops with
an error. Use the conda environment from `environment.yml` or, on a single GPU, set
`VLLM_ENABLE_V1_MULTIPROCESSING=0`, which runs the engine in the CLI's own process and patches
it there.

Run order:

1. **Token-sparsity setup** — parses the token flags and writes the worker hook. A no-op if
   no token strategy is active.
2. **Model configuration** — loads the HF config, resolves `H_q` / `H_kv` / `n_layers`,
   reports MHA or GQA.
3. **Data loading** — from exactly one of `--data`, `--lmeval-task`, or `--hf-dataset`.
4. **Head-merge configuration** — clusters `--hm-dynamic-prompts` sampled prompts over the
   requested layers and writes a per-layer cluster plan. A cache hit skips this entirely.
5. **Target selection** — `--hm-target-reduction` keeps the clustered layers deepest-first,
   each at its voted K, until the requested reduction is reached; the other layers stay at
   full `H_kv`. K is never rescaled.
6. **Cleanup** — frees the calibration model's GPU memory before vLLM starts.
7. **Run** — accuracy (`--evaluate`) or throughput, with the workers applying the merge.
8. **Summary** — a JSON block plus a human-readable summary.

### The Triton requirement

A merged group is an arbitrary, unequal, non-contiguous set of heads. The stock attention
kernels (`FLASH_ATTN`, `FLASHINFER`, `XFORMERS`) bake in a contiguous floor-division query→KV
map and **cannot express** CRELAY's clusters — they would produce wrong numbers with no
error. CRELAY therefore routes merged layers through its own arbitrary-K Triton kernel and
**refuses to run** otherwise:

- the Triton backend failing to import raises immediately;
- any merged layer found on a non-Triton impl raises in `assert_triton_backend`;
- a cluster set that is not a clean partition of the heads raises during setup;
- once vLLM has loaded the model, `verify.py` checks every attention layer: one built by a
  class CRELAY has no wrapper for, or a planned layer that did not merge, stops the engine.

There is no silent fallback anywhere on this path. A run labelled "merged" that quietly ran
unmerged would be worse than a crash.

### Tensor parallelism

`--tensor-parallel-size N` maps the global per-layer K onto each rank's KV slice. Clustering
is constrained so that **no cluster straddles a rank boundary**, and replicated KV heads are
never merged. `N` must be ≤ `H_kv`.

### Config caching

Cluster plans are cached under `config/<model>_<tag>/`, next to this file. `tp_size` and the calibration
dtype are part of the cache key, because both change the resulting clusters. Requesting a
subset of already-cached layers is a hit, so switching between throughput and `--evaluate`,
or narrowing `--hm-dynamic-layers`, does not re-run clustering. Layers outside the requested
set stay at full `H_kv`. The calibration prompts are not part of the key: to recalibrate on
other prompts, or on a different number of them, delete the plan's directory under `config/`.

---

## Caveats

### Calibration dtype

Gemma-family activations **overflow in float16**. vLLM refuses float16 for them outright, but
the HuggingFace calibration path has no such guard: a float16 load runs to completion and
produces NaN attention features, which every K-selector reads as "no redundancy here" and
declines to merge. CRELAY therefore forces bfloat16 for `gemma`, `gemma2`, `gemma3` and
`gemma3_text` regardless of what you request. Leave `CRELAY_ALLOW_NONFINITE_FEATURES` at `0`
so this fails loudly instead of quietly.

More generally: **a merged run is only comparable to a baseline in the same dtype.** Changing
the calibration or serving dtype invalidates the baselines you are comparing against.

### Hybrid and sliding attention models

For models mixing sliding-window and full attention (Gemma-3, Ministral), CRELAY currently
disables vLLM's hybrid cache manager in order to apply the merge. That escape **costs more KV
capacity than the merge recovers**, so do not expect — or report — a KV-capacity gain for
these models. This is a limitation of the escape, not of the merge itself.

A second, independent point about these models: a reduction in KV *heads* is not a
proportional reduction in KV *bytes*. A sliding layer stops caching once the context
passes its window, while a full layer keeps growing, so past a few thousand tokens most
of the cache lives in the full-attention layers — and the fraction rises with context
length. Fencing those layers off with the planner's `--hm-fence-attention protect` (a
`--hm-plan` option) therefore caps the
achievable byte saving far below the head-count figure. `ModelSpec.capacity_report()` in
`sparsity/head_merge/arch.py` reports both; quote the byte figure.

### Achieved vs requested reduction

`--hm-target-reduction` is a request, not a guarantee. The vote works in whole heads and
whole layers, so the realised reduction lands near — but rarely exactly on — the requested
budget. Report the achieved reduction the run prints, never the target you asked for.

### Acceptance thresholds are not calibrated

`--hm-accept`, part of the `--hm-plan` planner, compares the merged model against the
unmerged one on held-out
prompts, using mean KL, next-token top-1 agreement, and relative NLL. The
default thresholds are round numbers, not measured optima, and they are strict
enough to reject plans that serve perfectly well — start by widening them and
reading the reported values rather than trusting a PASS.

More importantly, all three are **averages over ordinary positions of ordinary
text**, so they are insensitive to failures that are sparse by nature. Long-range
retrieval is the clearest case: a model can lose the ability to copy a fact from
far back in the context while its next-token statistics barely move. Treat a PASS
as necessary and not sufficient, and keep a retrieval check in the loop for any
long-context deployment.
