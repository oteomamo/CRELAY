# How it works

CRELAY shrinks the KV cache by letting heads that behave alike share one entry. This page follows a
single layer from the first look at its heads to the smaller cache. The numbers come from a made-up
layer with eight KV heads, small enough to check by hand and computed with CRELAY's own code.

## What fills the cache

A language model writes one token at a time, and every new token looks back at all the tokens
before it. To avoid recomputing them, the server keeps two vectors per past token, a *key* and a
*value*. That store is the KV cache.

A layer looks back in several ways at once. Each of these ways is a **query head**, with its own
question to the text. It finds the answer in the keys and values of one **KV head**, which it may share
with other query heads. A layer keeps one key and one value per KV head, so the cache of one request
takes

```text
layers × KV heads × head size × 2 × bytes per number × tokens
```

For Llama-3.1-8B in bfloat16 that is 32 × 8 × 128 × 2 × 2 = 131,072 bytes, or 128 KiB for every
single token. A request of 8,000 tokens holds about 1 GB for as long as it runs. When the memory set
aside for the cache is full, vLLM cannot start another request, however idle the GPU's arithmetic
units are. Fewer KV heads mean less cache per token, and so more or longer requests side by side.

Models come in two layouts, and CRELAY handles both with the same options:

| Layout | KV heads | Example |
|---|---|---|
| Multi-head attention (MHA) | as many as query heads | Llama-2-7B: 32 and 32 |
| Grouped-query attention (GQA) | fewer; each serves a fixed block of neighbouring query heads | Qwen3-1.7B: 8 for 16 query heads |

## The idea in one picture

Heads of the same layer often read from the same places in the text. If heads 0, 2 and 5 all look at
the newest tokens, three separate keys and values for them hold much of the same information. CRELAY
stores one average in their place:

```text
KV head   looks mostly at           the cache then stores

   0      the newest tokens   ─┐
   2      the newest tokens   ─┼─   A = average of heads 0, 2 and 5
   5      the newest tokens   ─┘

   1      names               ─┬─   B = average of heads 1 and 4
   4      names               ─┘

   3      the first tokens    ─┐
   6      the first tokens    ─┼─   C = average of heads 3, 6 and 7
   7      the first tokens    ─┘
```

No query head is lost. One that used to read from head 0, 2 or 5 now reads from A, and still asks its
own question there.

## Step 1: watch the heads on a few prompts

CRELAY loads the model once, runs a few prompts through it and records how each KV head spreads its
attention over the tokens. That gives one pattern per KV head and prompt. Query heads that share a KV
head count towards the same pattern.

This step is called calibration. It needs no labels and no training. How much of a prompt it looks at
depends on the setting. The last column names CRELAY's command-line program and the
[scripts for the paper's tables](tables.md):

| Setting | What is compared | Used by |
|---|---|---|
| `short` | what the first five tokens attend to | the command line, `table2.py`, `table3.py` for some models |
| `final` | roughly what the last token attends to, over the whole prompt | `table4.py`, `table2.py` on request |
| `long` | the same, on long texts that the script writes itself | `table3.py` for the other models, `table2.py` on request |

With `short`, only the beginning of a prompt counts, however long the prompt is.

## Step 2: let three rules vote on a number

How many groups does the layer need? CRELAY asks three rules, and each has its own idea of "enough".

| Rule | What it looks for |
|---|---|
| **SIM** | Heads that point the same way. It joins the two most similar groups, again and again, as long as their average cosine similarity reaches a threshold, and reports how many groups are left. CRELAY runs it at 0.70, 0.80 and 0.90. |
| **Elbow** | The point where more groups stop paying off: the smallest number of groups that explains at least 85% of the differences between the heads. |
| **Silhouette** | Groups that are tight inside and far from each other. It takes the largest number of groups whose silhouette score reaches at least 85% of the best one. |

For each prompt, Elbow and Silhouette vote once and SIM three times, once per threshold. With three
prompts, the votes for the example layer are:

| | Elbow | Silhouette | SIM 0.70 | SIM 0.80 | SIM 0.90 |
|---|---|---|---|---|---|
| Prompt 1 | 4 | 4 | 4 | 5 | 5 |
| Prompt 2 | 3 | 3 | 3 | 4 | 5 |
| Prompt 3 | 3 | 3 | 3 | 4 | 4 |
| **Middle value** | **3** | **3** | **3** | **4** | **5** |

The last row holds the middle value (the median) of each column. The middle of that row is 3, so this
layer needs **three** KV heads. When there are two middle values, because the number of votes is even,
CRELAY takes the smaller one.

The [table scripts](tables.md) count the three SIM thresholds as three votes, as in this example. The
command line votes a little differently: it folds them into a single SIM vote, uses other thresholds
for a layer where these three cannot tell the heads apart, compares the patterns in its own way, and
adds a fourth rule unless you name the rules yourself; see [The vote](options.md#the-vote).

## Step 3: form the groups

With the number fixed, CRELAY averages the patterns over the prompts and joins the most similar
heads until three groups are left. Here they are heads 0, 2, 5, heads 1, 4 and heads 3, 6, 7. vLLM's
own attention kernels cannot read such groups, so CRELAY brings one that can; see
[Inside vLLM](inside-vllm.md#why-it-needs-its-own-kernel).

## Step 4: choose the layers

The target decides how many layers are merged. Take a model with eight layers of eight KV heads and a
target of 25%, which is 16 of 64 heads. CRELAY adds up what each layer gives, starting with the last
one:

| Layer | Voted heads | Removed here | Removed so far |
|---|---|---|---|
| 7 | 3 | 5 | 5 |
| 6 | 2 | 6 | 11 |
| 5 | 4 | 4 | 15 |
| 4 | 3 | 5 | 20 |

15 is nearer to 16 than 20 is, so layer 4 stays whole. The plan removes 15 of the 64 heads, or 23.4%.
Every merged run prints this *achieved* reduction next to the target, and it is the number to quote.

Why start at the end? The paper's argument is that a model suffers far more from merges in its early
layers.

You decide which layers may be merged at all. If all of them together give less than the target, all
of them are merged, and the result stays below it. The [table scripts](tables.md) allow the deepest 40%
of a model's layers and leave out a few by themselves: the two layers of Gemma-3-4B in that range that
see the whole text, and layer 27 of Llama-3.1-8B (in `table2.py` only at a target of 25%).

## Step 5: merge while serving

The result is a **merge plan**: for each layer, the groups that share an entry. While the model runs,
the example layer still computes eight keys and eight values for every token, but it stores only three
of each, one average per group. [Inside vLLM](inside-vllm.md#what-crelay-replaces) shows where in the
layer this happens.

| Stays as it is | Changes |
|---|---|
| all query heads | keys and values are averaged within each group |
| the checkpoint and the vLLM installation on disk | the number of KV heads in the merged layers |
| every layer outside the plan | the cache memory each token takes, and so how many tokens fit |

[Limits](limits.md#what-a-merge-does-not-do) lists what a merge does not save.

## When to calibrate again

A plan belongs to one model and one kind of work. Length matters in particular: heads that look alike
on a short question can drift apart in a long document. If you serve long prompts, make the plan with
the `long` setting of a [table script](tables.md#useful-options).

## What CRELAY is not

It does not train the model, it does not quantise, and it does not drop tokens. Methods that do drop
tokens can run on top of a merged cache; [Token eviction](token-eviction.md) shows three.

Two further options, a search for the layers that suffer least and a refit of the merged layers, go
beyond the paper's method and are off by default. They have
[a page of their own](measured-layers-and-refit.md).
