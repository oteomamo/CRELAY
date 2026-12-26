# CRELAY

**Composable KV-Head Consolidation for LLM Serving**

CRELAY makes the KV cache of a language model smaller. In the deeper layers it looks for key-value
heads that read from the same parts of a prompt, lets each group of them share one cache entry, and
serves the model in vLLM with fewer KV heads. It needs a handful of prompts and a few minutes. It does
not train anything, does not change the checkpoint and does not fork vLLM.

[Install CRELAY](installation.md) and [try a first run](first-run.md), or read
[how it works](how-it-works.md) before you touch a GPU.

## Find your way

<div class="grid cards" markdown>

- **[First run](first-run.md)**

    Serve a small model with about a quarter fewer KV heads, compare it with the original and read
    the report.

- **[How it works](how-it-works.md)**

    One layer followed by hand, from attention patterns to votes, groups and a smaller cache.

- **[Inside vLLM](inside-vllm.md)**

    How the merge gets into the engine, and which checks stop a run that would be wrong.

- **[Models](models.md)**

    The supported families, what is special about each, and how to add another one.

- **[Merge plans](plans.md)**

    Make a plan, serve it again later and load it in your own program. An optional test before
    serving goes beyond the paper.

- **[Measured layers and refit](measured-layers-and-refit.md)**

    Two opt-in methods that go beyond the paper.

- **[Token eviction](token-eviction.md)**

    Fewer heads and fewer tokens at the same time.

- **[The paper's tables](tables.md)**

    Scripts that calibrate, evaluate and print the paper's Tables 2, 3 and 4 on your GPU.

- **[Options](options.md)**

    What every option of the command line does, with its default.

- **[Limits and errors](limits.md)**

    What to watch out for, and what the messages mean.

</div>

## The paper

CRELAY is described in a paper accepted at ICAART 2027. The [paper page](paper.md) says how these
pages relate to it.
