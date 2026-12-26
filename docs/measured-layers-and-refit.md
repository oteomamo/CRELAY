# Measured layers and refit

> **Not part of the paper.** The two options on this page go beyond the paper's method. They are off by
> default, and the table scripts mark every result that was made with them.

The paper's method groups heads by their attention patterns, fills the target from the last layer
towards the first and leaves the weights alone. These options ask the model itself. The first one
chooses *which* layers to merge by trying them out. The second one adjusts the weights of the merged
layers to the merge. They can be used together or apart.

## Choosing the layers by measurement

```text
--hm-layer-choice measured
```

This replaces the vote and the rule "deepest layers first". CRELAY merges whole layers down to a
single KV head, or to one per GPU if there are several, and finds out which layers can take it:

1. It lets the unmerged model read some text and answer a set of short built-in questions, and
   remembers the probabilities the model gave to each next token.
2. It merges one candidate layer at a time and measures how far these probabilities move.
3. It keeps the layer that changes the output least and repeats the search with that layer already
   merged, until the target is reached as closely as whole layers allow.

Candidates are the layers you name with `--hm-dynamic-layers` or `--hm-layer-range`, or else all but
the first four. `--hm-protect-layers` leaves out single layers.

At the end CRELAY lets the merged model answer the built-in questions once more. Many of them have a
number as the answer, so it reports two figures: how many answers the model still finishes, and how
many still end on the same number as before. If either is below two thirds, it prints a warning. Take
that warning seriously if your model writes its own answers.

The search reads at most 1,024 tokens at a time. It cannot see damage that only shows in long
prompts, so test those yourself.

Every command with this option searches again. The plan is saved, and the output names its folder: load
it with [`--hm-load-config`](plans.md#serve-a-saved-plan) to serve it without a new search.

## Refitting the merged layers

```text
--hm-refit FOLDER
```

A plain average treats all heads of a group alike, and the rest of the layer does not know that its
heads now share their keys and values. The refit takes the finished plan and recomputes a few weight
matrices in the merged layers so that their output comes as close as possible to that of the original
layers. It solves this directly from a calibration text. There is no training loop, and all other
layers stay untouched.

| `--hm-refit-mode` | What is refitted | Models |
|---|---|---|
| `fitted` | what each shared key and value stores, and the layer's output projection | Llama, Mistral, Ministral, Yi |
| `output` | the output projection only; keys and values stay plain averages | also Qwen2, Qwen2.5, Qwen3 and Gemma-3 |
| `auto` (default) | `fitted` where the model allows it, otherwise `output` | |

CRELAY checks the result on text that the refit has not read. If the refitted model does not predict
that text better than the plainly merged one, it writes nothing and stops.

The result is a complete model in `FOLDER`, about as large as the original. **Its weights belong to one
plan.** The plan is stored in the folder, and the command line and the table scripts refuse to serve
the folder without it or with another one.

Other programs do not know the plan and do not warn you, so do not use the folder there as if it were an
ordinary checkpoint. After a refit in `output` mode the model then gives wrong answers. After one in
`fitted` mode it answers as it does in CRELAY, but no cache is saved.

Quantised checkpoints cannot be refitted, and the original model must be stored as safetensors.

## An example

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id meta-llama/Llama-3.1-8B-Instruct --max-model-len 4096 \
  --lmeval-task piqa --evaluate --max-batch 32 \
  --hm-enable --hm-layer-choice measured --hm-target-reduction 0.20 \
  --hm-layer-range "[20,31]" --hm-protect-layers 27 \
  --hm-refit ~/llama-3.1-refit
```

`--hm-layer-range` limits the search to the deepest 40% of the layers, as in the paper's method.
Layer 27 is left out because this model needs it to find things in long texts. A
[script](tables.md#which-layers-does-a-model-need) finds such layers.

To serve the refitted model again later, name its folder as the model and the plan inside it:

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id ~/llama-3.1-refit --max-model-len 4096 \
  --lmeval-task piqa --evaluate --max-batch 32 \
  --hm-enable --hm-load-config ~/llama-3.1-refit/crelay_refit.json
```

## Use a text like your own

Both options read the WikiText-2 training text unless you name another one:

```text
--hm-calibration-text my_text.txt
```

The refit in particular is fitted to what it reads, so a file with the kind of text your model will
read and write is the better choice. It needs at least 10,240 tokens, counted with the model's own
tokenizer. The refit can use about 166,000 and prints a warning when it gets fewer. The last tenth of
the file is only used to check the result.

## Before you rely on it

- Compare against the original on your own prompts, with the length and the kind of answers you need.
- The refit helps the model reproduce its old output. It does not teach it anything new.
- The unmerged baseline is always the original model, never the refitted folder.
