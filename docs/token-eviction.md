# Token eviction

CRELAY stores every token for fewer heads. A second group of methods stores fewer tokens: they drop
those that seem unimportant. The two cut in different directions, so they can be used together.

```text
                 tokens
            ┌──────────────┐
  KV heads  │ ■ ■ ■ ■ ■ ■ ■│    CRELAY          fewer rows
            │ ■ ■ ■ ■ ■ ■ ■│    token eviction  fewer columns
            │ ■ ■ ■ ■ ■ ■ ■│
            └──────────────┘
```

The shares that remain are multiplied: 80% of the heads and half of the tokens, for example, leave
0.8 × 0.5 = 40% of the entries.

This repository contains token eviction for one purpose: to show that it can be combined with a merged
cache. It is not a recommendation for any of these methods, and CRELAY does not need them.

## The three policies

| Policy | What the model can still look at | Share of the prompt |
|---|---|---|
| **H2O** | the parts that received the most attention while the prompt was read, and the latest ones | 75% |
| **Recent** | the first 16 tokens, and the latest ones | 75% |
| **SnapKV** | the parts that the last 32 tokens look at most, and the end of the prompt with these 32 | 20% |

They are compact versions written for this repository, not the original programs. All three work on
vLLM's blocks of 16 tokens and choose once, when the prompt has been read. What the model writes
itself always stays. On a merged model the policies see the shared heads, exactly as attention does.

The choice is the same for all layers, with one exception: a layer with a
[sliding window](models.md#models-with-sliding-windows) ignores it as soon as the text is longer than
the window.

## Run it

```sh
python reproduce/table3.py --models qwen3-8b --tasks niah --lengths 2048
```

This hides a number in a text of about 2,000 tokens, asks for it, and reports how often the answer is
right: with every token kept and under each of the three policies, for the original and the merged
model alike. Choose policies with `--evictions`, and change how much they keep with `--keep-ratio`
(H2O and Recent) and `--snapkv-keep-ratio`. [The paper's tables](tables.md) has more about the script.

## What to keep in mind

- **What is dropped cannot be looked up later.** Only the first token of the answer is chosen with the
  whole prompt in view. *Recent*, for example, always drops the quarter of the prompt that follows its
  first 16 tokens. If the answer is in there, the model misses it, merged or not.
- **The script measures accuracy, not memory.** Dropped blocks are hidden from the model but stay
  allocated until the request ends.
- **Use the script, not the command line.** The options for token eviction of
  `CRELAY.cli.vllm_hm` [do not work correctly](options.md#token-eviction) at the moment.
