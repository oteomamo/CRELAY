# Options

All options of `python -m CRELAY.cli.vllm_hm`, by topic. The [table scripts](tables.md) have options
of their own.

## Model and engine

| Option | Default | Meaning |
|---|---|---|
| `--model-id` | required | Hugging Face id or local folder of the model |
| `--max-model-len` | the model's own limit | longest prompt plus answer that vLLM accepts, in tokens; lower it if the cache does not fit |
| `--gpu-mem-util` | 0.95 | share of the GPU memory that vLLM may use |
| `--max-batch` | 1 | number of requests vLLM works on at the same time; raise it, for example to 32, or the run is slow |
| `--tensor-parallel-size`, `--tp` | 1 | number of GPUs that share the model; for a merged model it must divide both the query heads and the KV heads |
| `--max-length` | 4096 | longest calibration prompt, in tokens; a smaller value saves memory |

## Prompts and tasks

Name one source of prompts. If you use `--limit` or `--sample-index`, the calibration takes its prompts
from the ones they select. All prompts are sent as plain text, without a chat template.

With `--data` and `--lmeval-task` together, CRELAY calibrates on your file and, with `--evaluate`,
measures the accuracy on the task. The votes are then kept under the name of the task. If
`CRELAY/config/<model>_<task>` already exists, delete it first, or CRELAY may use the
[old votes](first-run.md#good-to-know) in it instead of your file.

| Option | Default | Meaning |
|---|---|---|
| `--data` | | JSON file with a list of requests, each with a `prompt` and the number of tokens to generate in `max_new_tokens` |
| `--lmeval-task` | | a task of lm-eval, such as `piqa` |
| `--hf-dataset` | | a dataset from the Hugging Face Hub; its `validation` part is read |
| `--limit` | all | use only the first requests or questions |
| `--sample-index` | | pick single requests: positions such as `0-9,20` for tasks and datasets, `id:a,b` for entries of a `--data` file that have an `id`; an accuracy run still uses all questions |

## What to measure

| Option | Default | Meaning |
|---|---|---|
| `--evaluate` | off | measure the accuracy on `--lmeval-task` instead of the speed |
| `--num-fewshot` | 0 | examples shown before each question; `task` uses the number the task itself defines |
| `--max-seq-lengths` | 4096 | prompt lengths for lm-eval's long-text tasks (`niah_…`, `ruler_…`), for example `4096,8192`; `--max-model-len` has to be larger than the longest one, or the prompts are cut. These tasks need the package `wonderwords` and, in every run, a `--data` file |
| `--temperature`, `--top-p` | 0, 1 | how the next token is chosen in a speed run |
| `--skip-throughput` | off | leave out the speed run; without `--evaluate` the command then only makes the plan |
| `--lmeval-backend` | `vllm` | `hf` evaluates the unmerged model with Hugging Face Transformers, as a slow cross-check. It always runs in float16, so do not use it for Gemma-3, and always without examples (it ignores `--num-fewshot`). Do not use it with `--hm-enable` either, because it does not follow the groups of a plan |
| `--skip-generation` | off | with `--lmeval-backend hf` and `--data`: leave out its memory measurement |
| `--lmeval-split` | `test` | only matters for a fallback that loads MMLU without lm-eval |

A speed run generates exactly `max_new_tokens` tokens for every request, and 64 for prompts from a task
or dataset, so that two runs do the same amount of work.

## Merging

| Option | Default | Meaning |
|---|---|---|
| `--hm-enable` | off | merge KV heads. Without it the model runs unmerged, and most other `--hm-…` options are ignored without a message |
| `--hm-target-reduction` | none | share of all KV heads to remove, for example `0.25`. Without it, or if the votes offer less, every layer that may be merged gets its voted number. `--hm-layer-choice measured` does not run without a target, and `--hm-plan` [should always have one](plans.md#test-a-plan-before-it-is-served) |
| `--hm-dynamic-layers` | the last 14 layers | layers that may be merged, as pairs of first and last layer: `"[20,31]"` or `"[20,25],[28,31]"`. With `--hm-layer-choice measured` the default is all but the first four. `--hm-plan` takes only layers from the deepest 40%, whatever you name here, unless you lower `--hm-fence-shallow` |
| `--hm-layer-range` | | another name for the same setting; `--hm-dynamic-layers` wins |
| `--hm-load-config` | | serve a [saved plan](plans.md) instead of calibrating |

If a plan would merge nothing, the run stops.

## The vote

| Option | Default | Meaning |
|---|---|---|
| `--hm-dynamic` | off | calibrate on several prompts; without it only the first one counts. `--hm-plan` always uses several |
| `--hm-dynamic-prompts` | 3 | number of prompts; the paper uses 5 |
| `--hm-dynamic-methods` | `elbow,silhouette,sim,stability` | the rules that vote |
| `--hm-dynamic-strategy` | `median_k` | how the votes become one number |

The rules `elbow`, `silhouette` and `sim` are described in [How it works](how-it-works.md). The
fourth, `stability`, is not in the paper. It asks which number of groups gives the same groups on
different prompts, and casts one vote per layer. If the log says that it `cast NO votes`, nothing is
wrong: no number was stable, or there was only one prompt, and the other rules decide.

The command line treats SIM differently from the paper, too. Its three thresholds share a single vote,
and when they cannot tell the heads apart, CRELAY replaces them with thresholds taken from the heads
themselves. The log then says `guarded`. The command line also compares the attention patterns in its
own way. For the settings of the table scripts, make the plan with [one of
them](plans.md#where-plans-come-from).

`median_k` is the paper's rule. The other strategies exist for experiments: `highest_k`,
`highest_mean_k` and `median_k_conservative` lean towards more heads, while `min_delta_ppl`,
`per_method_min_ppl` and `median_k_ppl` try the voted numbers on the calibration prompts and look at
the loss, which takes much longer.

## Measured layers and refit

These two methods are [not part of the paper](measured-layers-and-refit.md).

| Option | Default | Meaning |
|---|---|---|
| `--hm-layer-choice` | `deepest` | `measured` replaces the vote by a search for the layers that suffer least |
| `--hm-protect-layers` | none | layers never to merge, for example `27` or `20-23,27`; works with `measured` and with `--hm-plan` only; to keep a layer out of the vote, leave it out of `--hm-dynamic-layers` |
| `--hm-refit` | off | refit the merged layers and write the model to this folder |
| `--hm-refit-mode` | `auto` | `fitted`, `output` or `auto` |
| `--hm-calibration-text` | WikiText-2 | text file for both methods |

## Testing a plan first

Together with `--hm-enable`, `--hm-plan` turns on the
[planner](plans.md#test-a-plan-before-it-is-served), which is not part of the paper either. The
options below need it.

| Option | Default | Meaning |
|---|---|---|
| `--hm-fence-shallow` | 0.60 | share of the layers, counted from the first, that stay unmerged |
| `--hm-fence-protect-last` | 0 | number of layers at the end that stay unmerged |
| `--hm-fence-attention` | `merge` | for models with sliding windows: `protect` leaves the layers with full context alone, `only` merges nothing but them |
| `--hm-k-floor` | 1 | smallest number of KV heads a layer may keep |
| `--hm-holdout-prompts` | 4 | prompts for the test, taken after the ones used for calibration |
| `--no-hm-accept` | | skip the test |
| `--hm-accept-kl`, `--hm-accept-top1`, `--hm-accept-nll` | 0.05, 0.95, 0.02 | the limits of the test |
| `--hm-accept-max-length` | 512 | longest text per test prompt, in tokens |
| `--hm-backoff-step`, `--hm-backoff-min`, `--hm-backoff-rounds` | 0.05, 0.05, 4 | how far the target goes down after a failed test, where it stops, and how many attempts are made |
| `--hm-backoff-exhausted` | `abort` | what happens if no attempt passes: `abort`, `ship_last` or `ship_none` |

## Token eviction

> **Do not use these options for now.** They free parts of the cache without telling the model, which
> then reads the wrong entries. Its answers can turn into nonsense without an error. To combine CRELAY
> with token eviction, use `reproduce/table3.py`, which has an implementation of its own; see
> [Token eviction](token-eviction.md).

`--ts-enable`, `--ts-keep-last`, `--token-strategy`, `--token-sparsity-ratio`, `--hh-size`,
`--recent-size`, `--hh-ratio`, `--recent-ratio`, `--sliding-window`

## Variables

| Variable | When |
|---|---|
| `VLLM_ATTENTION_BACKEND=TRITON_ATTN` | in every run that serves a merged model; [why](inside-vllm.md#why-it-needs-its-own-kernel) |
| `VLLM_ENABLE_V1_MULTIPROCESSING=0` | to run the engine in the same process, which some [Python installations](inside-vllm.md#how-it-reaches-the-engine-process) need |
| `CUDA_VISIBLE_DEVICES` | to choose the GPUs, as usual |
| `VLLM_NO_USAGE_STATS=1` | to stop vLLM from sending usage statistics to its developers |

Leave variables that begin with `CRELAY_` unset. CRELAY sets some of them itself, and the others are for
experiments. Three of them, `CRELAY_HM_ROUTING`, `CRELAY_HM_REQUIRE_PATCH` and
`CRELAY_ALLOW_NONFINITE_FEATURES`, can switch off [checks](inside-vllm.md#what-is-checked) that protect
you from wrong results.
