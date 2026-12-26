# Models

CRELAY needs to know how a model arranges its heads, so support comes per family of models. If you
name a model that CRELAY has no support for, the run stops with an error. It never runs the original
model and calls it merged.

## Supported families

| Family | For example | KV layout | Worth knowing |
|---|---|---|---|
| **Llama** | Llama-2, Llama-3.x, Mistral, Yi | Llama-2-7B and 13B have one KV head per query head, the newer ones share them | The simplest case. |
| **Ministral** | Ministral-8B-Instruct-2410 | shared | Runs through the Llama code. Read [sliding windows](#models-with-sliding-windows) first. |
| **Qwen2 and Qwen2.5** | Qwen2.5-7B-Instruct | shared | Queries, keys and values have a bias, which CRELAY takes into account. |
| **Qwen3** | Qwen3-8B, Qwen3-1.7B | shared | Normalises every head before the rotary embedding. CRELAY merges after both. |
| **Gemma-3** | gemma-3-4b-it | shared | The same normalisation as Qwen3, [sliding windows](#models-with-sliding-windows), and [bfloat16 only](#number-formats). Leave out the [layers with full context](#models-with-sliding-windows). |

The options are the same for all of them. CRELAY reads the number of query heads, KV heads and
layers from the model's configuration.

The paper reports results for Llama-2-7B and 13B, Llama-3.1-8B, Ministral-8B, Qwen3-8B and
Gemma-3-4B. The other models in the table, among them Mistral, Yi and all of Qwen2 and Qwen2.5, were
not part of its experiments, so check a plan for them with particular care.

Models with a single KV head per layer have nothing to merge.

## Models with sliding windows

Gemma-3 and Ministral mix two kinds of layers. Some see the whole context, others only the most recent
part of it, their window. vLLM normally saves memory on the second kind by dropping what has left the
window.

vLLM 0.11 can do this only while every layer stores the same amount per token. A merge plan changes
that amount for some layers, so CRELAY has to switch this saving off, and then every layer keeps the
whole context. **With texts much longer than the window, a merged model therefore holds fewer tokens
than the original.** For Gemma-3, whose window is short, that is the usual case. The merge still works
and its accuracy can be studied, but do not count on it to save memory with these two models, and do not
report a gain in capacity.

**Leave Gemma-3's layers with full context unmerged**, as the paper does. The table scripts do this by
themselves only for gemma-3-4b-it, and not with `--layer-choice measured`. The command line does not
do it by itself, so name the other layers. For gemma-3-4b-it, layers 23 and 29 are the ones to leave
out of the deepest 40%:

```text
--hm-dynamic-layers "[21,22],[24,28],[30,33]"
```

## Number formats

CRELAY calibrates in the format the checkpoint is stored in, if that is bfloat16 or float16. The
command line also serves in this format, so a model stored in float16, such as Llama-2, runs in
float16 there. The table scripts serve every model on this page in bfloat16. Two rules follow:

- **Gemma-3 must not run in float16.** Its activations are too large for that format and turn into
  invalid numbers. CRELAY picks bfloat16 for it by itself.
- **Compare like with like.** A merged model can only be compared with an unmerged one that runs in
  the same format. Changing the format of one means measuring the other again.

GPUs older than NVIDIA's Ampere generation cannot run bfloat16 in vLLM.

## Adding a family

The work has two halves: calibration has to find the heads in the Hugging Face model, and serving has
to merge them in the vLLM model.

1. Find the attention class that vLLM 0.11 uses for the model and import it in `_safe_imports` in
   `CRELAY/sparsity/head_merge/vllm_worker_init.py`.
2. Write a builder in the same file, starting from the family that is most alike, and add it to the
   `builders` table. If the model normalises each head, start from Qwen3 or Gemma-3 and not from
   Llama, because the merge has to come after the normalisation and after the rotary embedding.
3. Make sure that calibration finds the heads. There are three places:
    - The command line hooks into the function `eager_attention_forward` of the model's Hugging Face
      code, which has to exist.
    - The `short` calibration of the table scripts looks for the query and key projections in
      `CRELAY/sparsity/head_merge/online_heads.py`. The checks there run in order. Put a more specific
      one before a more general one, or the wrong one answers first and the heads are grouped wrongly
      without an error.
    - The `final` and `long` calibration read `self_attn.q_proj` and `self_attn.k_proj` of every layer;
      see `calibrate_final_query` in `reproduce/common.py`. `table3.py` uses `long` for every model it
      does not know.
4. Run a small model of the family. The check after loading (see [Inside vLLM](inside-vllm.md))
   reports whether every planned layer was merged.
5. Compare the merged with the unmerged model on a task you know well, starting with a small
   reduction. A mistake in the order of the steps or in the layout of the heads usually shows as
   nonsense output.

Falcon shows why both halves matter. The code for merging vLLM's Falcon layers exists, but the command
line cannot calibrate a Falcon model and stops with an error. Falcon is therefore not supported.
