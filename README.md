<div align="center">

# CRELAY

## Composable KV-Head Consolidation for LLM Serving

![ICAART 2027: accepted][icaart-shield]
[![Documentation][docs-shield]][docs-link]
[![License: MIT][license-shield]][license-link]
[![vLLM 0.11.0][vllm-shield]][vllm-link]
![Python 3.11][python-shield]

</div>

CRELAY makes the KV cache of a language model smaller, so that one GPU can serve more or longer
requests at the same time. In the deeper layers it looks for key-value heads that read from the same
parts of a prompt, lets each group of them share one cache entry, and serves the model in
[vLLM](https://github.com/vllm-project/vllm) with fewer KV heads.

It needs a handful of prompts and a few minutes on one GPU. Nothing is trained, the checkpoint stays
as it is, every query head keeps working, and vLLM is neither forked nor changed on disk. Every token
stays in the cache. If you want to drop some as well, [Token eviction](docs/token-eviction.md) shows
three methods that run on a merged model.

## Contents

- [How it works](#how-it-works)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Supported models](#supported-models)
- [Before you rely on it](#before-you-rely-on-it)
- [The paper's tables](#the-papers-tables)
- [Documentation](#documentation)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)
- [Reference](#reference)
- [License](#license)

## How it works

In every layer of a model, *query heads* look back at the text so far, and each of them reads from one
*KV head*. A KV head stores one key and one value for every token. When the memory for this cache is
full, new requests have to wait. Often several KV heads serve to look at the same tokens. CRELAY stores
one average for such a group:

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

All query heads stay. Those that used to read from head 0, 2 or 5 now read from A, and so on.

The groups are found once and then used for every request:

```text
CALIBRATE   once per model and kind of prompt
            a few prompts  →  where every KV head looks
                           →  three rules vote on the number of groups per layer
                           →  the median decides, similar heads form the groups

PLAN        from the last layer towards the first, until the target is reached

SERVE       inside vLLM, on every request
            keys and values  →  one average per group  →  a smaller cache
```

[How it works](docs/how-it-works.md) follows one layer through all of this, with an example you can
check by hand.

## Installation

You need Linux, an NVIDIA GPU of the Ampere generation or newer with a recent driver, and a C compiler
(`gcc` or `clang`). With conda, this installs everything else, including Python 3.11 and vLLM 0.11.0:

```sh
git clone https://github.com/oteomamo/CRELAY.git
cd CRELAY
conda env create -f environment.yml
conda activate CRELAY
```

Without conda, use an environment with Python 3.11 and replace the last two lines by:

```sh
pip install -r requirements.txt
pip install -e .
```

[Installation](docs/installation.md) has a check for the finished setup, notes for the Python of
Debian and Ubuntu, and the login that Llama and Gemma models need.

## Quick start

Serve a small model with about a quarter fewer KV heads and measure its accuracy on 500 questions.
No login is needed:

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id Qwen/Qwen3-1.7B --max-model-len 4096 \
  --lmeval-task piqa --evaluate --limit 500 --max-batch 32 \
  --hm-enable --hm-dynamic --hm-dynamic-prompts 5 \
  --hm-dynamic-layers "[17,27]" \
  --hm-dynamic-methods "elbow,silhouette,sim" \
  --hm-target-reduction 0.25
```

Look for these two lines in the output. The first says that the engine merged what was planned, the
second how much was removed:

```text
[CRELAY-HM] verified: 11/11 planned layers merged across 28 attention blocks (Qwen3Attention)
Head reduction: 24.6% (target was 25.0%)
```

An error that ends in `JSONDecodeError: Expecting value` can appear between them. It comes from vLLM's
usage report and [does no harm](docs/limits.md#while-the-engine-starts).

For the original model, run the same command without the `--hm-…` options.

[First run](docs/first-run.md) explains each option and shows how to calibrate on your own prompts.
[Merge plans](docs/plans.md) shows how to make a plan that you can keep and load in your own program.

## Supported models

| Family | For example |
|---|---|
| **Llama** and models built like it | Llama-2, Llama-3.x, Mistral, Ministral-8B, Yi |
| **Qwen2 and Qwen2.5** | Qwen2.5-7B-Instruct |
| **Qwen3** | Qwen3-8B, Qwen3-1.7B |
| **Gemma-3** | gemma-3-4b-it |

If CRELAY does not know a model's attention layers, the run stops with an error. It never runs the
original model and calls it merged. [Models](docs/models.md) has the details and the steps for adding a
family.

## Before you rely on it

- **Test the merged model on your own work.** The cost in accuracy depends on the model, the task and
  the reduction. The paper measures questions with given answers and facts hidden in long texts. If
  your model writes its own text, start with a small reduction and compare the text with the original's.
- **Quote the achieved reduction, not the target.** CRELAY removes whole heads in whole layers, so
  the two are rarely equal.
- **Do not count on saving memory with Gemma-3 and Ministral.** Some of their layers see only a window
  of the text, and vLLM normally stores no more than that window for them. It cannot do so once layers
  are merged. With texts longer than the window, which are common with Gemma-3, this can cost more
  memory than the merge saves.
- **The vote in the quick start is not exactly the paper's.** For example, one of the three rules
  works with three thresholds. The quick start counts them as one vote, the scripts for
  [the paper's tables](#the-papers-tables) as three.

[Limits and errors](docs/limits.md) has the full list and explains the most common messages.

## The paper's tables

`table2.py`, `table3.py` and `table4.py` in the folder `reproduce/` calibrate, evaluate and print
Tables 2, 3 and 4 of the paper on your GPU. A whole table can take many hours, so start with a small
part of one:

```sh
python reproduce/table2.py \
  --models qwen3-8b --settings baseline,25 --tasks piqa
```

Results, plans and logs go to `runs/`. [The paper's tables](docs/tables.md) explains all three scripts.

## Documentation

| Page | What it covers |
|---|---|
| [Installation](docs/installation.md) and [First run](docs/first-run.md) | from nothing to a merged model and its report |
| [How it works](docs/how-it-works.md) | attention patterns, votes, groups and layers, by example |
| [Inside vLLM](docs/inside-vllm.md) | how the merge reaches the engine, the attention kernel, the checks |
| [Models](docs/models.md) | supported families, sliding windows, number formats, adding a family |
| [Merge plans](docs/plans.md) | keeping, loading and writing a plan, and an optional test that is not part of the paper |
| [Measured layers and refit](docs/measured-layers-and-refit.md) | two opt-in methods that are not part of the paper |
| [Token eviction](docs/token-eviction.md) | combining fewer heads with fewer tokens |
| [The paper's tables](docs/tables.md) | the three scripts, their options and their output |
| [Options](docs/options.md) and [Limits and errors](docs/limits.md) | for looking things up |

## Repository layout

```text
CRELAY/                      the library
  cli/vllm_hm.py             command line: calibrate, plan, serve, measure
  sparsity/head_merge/       votes, groups, plans, vLLM hook, attention kernel
  sparsity/token_sparsity/   token eviction, to show that both can be combined
reproduce/                   scripts for the paper's tables and for finding layers a model needs
docs/                        the documentation
```

## Contributing

Issues and pull requests are welcome. A guide for contributors is coming soon.

## Reference

The paper has been accepted at ICAART 2027. Its link and the citation are coming soon.

## License

CRELAY is released under the [MIT License](LICENSE). The attention kernel in
[`triton_hm_attention.py`](CRELAY/sparsity/head_merge/triton_hm_attention.py) is derived from vLLM and
stays under the [Apache License 2.0](LICENSES/Apache-2.0.txt).

[icaart-shield]: https://img.shields.io/badge/ICAART%202027-accepted-702838
[docs-shield]: https://img.shields.io/badge/docs-read%20online-2f6f8f
[docs-link]: https://oteomamo.github.io/CRELAY/
[license-shield]: https://img.shields.io/badge/license-MIT-3c7a3c
[license-link]: LICENSE
[vllm-shield]: https://img.shields.io/badge/vLLM-0.11.0-555555
[vllm-link]: https://github.com/vllm-project/vllm/releases/tag/v0.11.0
[python-shield]: https://img.shields.io/badge/python-3.11-555555
