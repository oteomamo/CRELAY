# First run

This page merges a small model that needs no login, Qwen3-1.7B, and compares it with the original. It
takes a few minutes, plus the time to download the model, which is about 4 GB. Run the commands from
the repository folder, in the environment from [Installation](installation.md).

## 1. Measure the original

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id Qwen/Qwen3-1.7B --max-model-len 4096 \
  --lmeval-task piqa --evaluate --limit 500 --max-batch 32
```

This serves the unmerged model in vLLM and lets it answer the first 500 questions of PIQA, a test
about everyday physical common sense. At the end you get a report in JSON and a short summary with the
accuracy. The output is long. To keep it for the comparison below, add `2>&1 | tee original.log` to the
end of this command and `2>&1 | tee merged.log` to the end of the next one.

These pages call this program, `CRELAY.cli.vllm_hm`, *the command line*. The programs in `reproduce/`
are *the [table scripts](tables.md)*.

The variable in front selects the attention kernel that merged layers need. The original would also run
without it, but with another kernel, and the comparison would no longer be about the merge alone.

## 2. Merge a quarter of the KV heads

CRELAY first runs a few prompts through the model and watches which KV heads behave alike. This is
called *calibration*. Then it puts such heads into groups, and a group needs only one entry in the
cache. One command does all of it:

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id Qwen/Qwen3-1.7B --max-model-len 4096 \
  --lmeval-task piqa --evaluate --limit 500 --max-batch 32 \
  --hm-enable --hm-dynamic --hm-dynamic-prompts 5 \
  --hm-dynamic-layers "[17,27]" \
  --hm-dynamic-methods "elbow,silhouette,sim" \
  --hm-target-reduction 0.25
```

The new options mean:

| Option | Meaning |
|---|---|
| `--hm-enable` | merge KV heads; without it you measure the original |
| `--hm-dynamic` | calibrate on several prompts instead of only the first |
| `--hm-dynamic-prompts 5` | use five prompts, here taken from PIQA itself |
| `--hm-dynamic-layers "[17,27]"` | the layers that may be merged, here from 17 to 27; the model has 28, numbered from 0, so these are the deepest 40% |
| `--hm-dynamic-methods` | the [rules that vote](how-it-works.md#step-2-let-three-rules-vote-on-a-number) on the number of groups |
| `--hm-target-reduction 0.25` | aim for a quarter of all KV heads in the model |

## 3. Read the output

CRELAY first loads the model to watch its heads, and prints a vote for each layer. If you have run this
command before, these lines are missing, because the [votes are kept](#good-to-know):

```text
[Median-L17] elbow: per-prompt=[3, 5, 4, 4, 5] -> median=4
[Median-L17] silhouette: per-prompt=[2, 2, 4, 2, 2] -> median=2
[Median-L17] sim: per-prompt=[4, 8, 7, 7, 8] -> median=7
[Median-L17] method medians=[4, 2, 7] -> K=4
```

Layer 17 keeps 4 of its 8 KV heads. Your numbers may differ a little. When all layers have voted,
CRELAY frees the memory and starts vLLM. This line tells you that the engine really merged what was
planned:

```text
[CRELAY-HM] verified: 11/11 planned layers merged across 28 attention blocks (Qwen3Attention)
```

If you do not see it, there is no merged run: CRELAY stops with an error instead of continuing
unmerged.

A long error that ends in `JSONDecodeError: Expecting value` can follow. It
[does no harm](limits.md#while-the-engine-starts): only vLLM's usage report has failed, and the run goes
on.

The summary at the end now says how much was removed:

```text
Head reduction: 24.6% (target was 25.0%)
```

Quote the first number when you report a result, not the target. CRELAY removes whole heads in whole
layers, so it rarely hits the target exactly. It also stops when the vote offers no more to merge. That
happened here just below 25%, so a higher target would change nothing. To remove more, allow more
layers.

Now compare two things with the first run:

- **Accuracy**, in the summary. PIQA gets two values. Compare `acc_norm,none`, the one the
  [table scripts](tables.md) use; it allows for answers of different length. How much a merge costs
  depends on the model, the task and the reduction. This model was chosen because it is quick to try,
  not because it is a typical case.
- **Cache size**, in vLLM's line `GPU KV cache size: … tokens`. A quarter fewer heads make room for
  about a third more tokens. If you kept the output, this shows both:

    ```sh
    grep "KV cache size" original.log merged.log
    ```

## 4. Use your own prompts

You can also calibrate on prompts of your own. Put them into a file, here `prompts.json`:

```json
[
  {"prompt": "List three uses of a paper clip.", "max_new_tokens": 64},
  {"prompt": "Why is the sky blue? Answer briefly.", "max_new_tokens": 64},
  {"prompt": "How does a lake differ from a pond?", "max_new_tokens": 64}
]
```

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id Qwen/Qwen3-1.7B --max-model-len 4096 \
  --data prompts.json --max-batch 32 \
  --hm-enable --hm-dynamic --hm-dynamic-prompts 3 \
  --hm-dynamic-layers "[17,27]" \
  --hm-dynamic-methods "elbow,silhouette,sim" \
  --hm-target-reduction 0.25
```

The vote compares what the first five tokens of each prompt attend to. Use prompts that begin
differently: a second prompt with the same beginning adds nothing, and neither does a longer one.
[How it works](how-it-works.md#step-1-watch-the-heads-on-a-few-prompts) lists the other ways to
calibrate.

Without `--evaluate`, the command generates `max_new_tokens` tokens for every prompt and reports the
speed. The prompts are sent as they are, without a chat template.

The command does not print the answers, and its speed says nothing about their quality. Read some
before you use a merged model for real work: make a [plan that can be
loaded](plans.md#where-plans-come-from) and use it in [your own
program](plans.md#use-a-plan-in-your-own-program).

## Good to know

- **Votes are kept.** CRELAY saves the votes in a folder named after the model and the task, here
  `CRELAY/config/qwen3_1_7b_piqa`, and uses them again on the next run, also when you change the
  target. It does not notice that the prompts or their number have changed. After such a change,
  delete the folder to calibrate again. For your own files its name ends in `_json`, whatever the file
  is called, or in the name of the task if you also give `--lmeval-task`. Prompts from `--hf-dataset`
  share the `_json` folder.
- **Other models.** Change `--model-id` and the layers. Every run prints the number of layers near the
  start, for example `layers=28`. For the deepest 40% of a model with *n* layers, start at 0.6 × *n*,
  rounded up, and end at *n* − 1. For Qwen3-8B, which has 36, that is `"[22,35]"`. Some models have
  layers to leave out: use `"[20,26],[28,31]"` for Llama-3.1-8B, which needs
  [layer 27](tables.md#which-layers-does-a-model-need) for long texts, and see
  [Models](models.md#models-with-sliding-windows) for Gemma-3.
- **Not enough memory?** If the error says `is less than desired GPU memory utilization`, another
  program uses part of the GPU. Close it, or give vLLM less, for example with `--gpu-mem-util 0.8`. If
  the cache does not fit, lower `--max-model-len`. Gemma-3, for example, asks for 131,072 tokens
  unless you limit it.

## Next steps

- [How it works](how-it-works.md) explains the votes and the groups.
- [Merge plans](plans.md) shows how to keep a plan and use it elsewhere.
- [Limits and errors](limits.md) lists what to watch out for.
