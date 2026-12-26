# Limits and errors

The first part of this page says what a merge can and cannot do for you. The second part explains the
messages you are most likely to meet.

## Before you rely on a plan

**Test what you will really use it for.** The paper measures questions with given answers and the
retrieval of a number from a long text. Writing long answers is a different task: a small error in one
token is carried into the next. If your model writes text, code or calculations, start with a small
reduction, [read what it writes](plans.md#use-a-plan-in-your-own-program) and compare that with the
original before you trust a plan.

**A plan fits one model and one kind of prompt.** Heads that look alike on a short question can drift
apart in a long document. The command line compares only what the first five tokens of each prompt
attend to, so long prompts in your `--data` file do not help. If you serve long prompts, make the plan
with `--calibration long` of a [table script](tables.md#useful-options) and [load
it](plans.md#serve-a-saved-plan).

**Some models have a layer they cannot spare.** If it is merged, the model misses facts in long texts,
and a test with short questions may not show it. `probe_layers.py`
[finds such layers](tables.md#which-layers-does-a-model-need).

**Report the achieved reduction.** Every merged run prints it at the end, next to the target if you
gave one. The two are rarely equal, because CRELAY removes whole heads in whole layers. The result can
also be well below the target, because CRELAY stops when the vote offers no more to merge. If a higher
target changes nothing, allow more layers.

**The command line's vote is not exactly the paper's.** [The vote](options.md#the-vote) lists the
differences. For the settings of the table scripts, make the plan with
[one of them](plans.md#where-plans-come-from).

**Do not use the command line's options for token eviction.** They can turn the answers into nonsense
without an error; see [Token eviction](options.md#token-eviction).

**Compare runs that differ in one thing only.** Use the same number format, the same prompts and the
same command for the original and the merged model, and leave out the `--hm-…` options for the
original.

## What a merge does not do

- **It does not lower the GPU memory in use.** vLLM still fills the share you allow with
  `--gpu-mem-util`, so `nvidia-smi` shows no difference. What grows is the number of tokens that fit.
- **It does not speed up the arithmetic.** Keys and values are still computed for all heads before
  they are averaged. What gets smaller is the cache per token and the amount of data read from it.
- **It does not reliably save memory on Ministral and Gemma-3.** With texts longer than the window, a
  merged model can hold fewer tokens than the original; see
  [Models with sliding windows](models.md#models-with-sliding-windows).
- **It does not follow newer versions of vLLM by itself.** CRELAY replaces parts of version 0.11.0, and
  its package installs no other.
- **It is not a server.** The command line runs a fixed set of prompts. To use a merged model in a
  program, [load the plan there](plans.md#use-a-plan-in-your-own-program).

The command line and the table scripts also run without compiled CUDA graphs and without prefix caching,
merged or not. Their speeds are therefore lower than those of a vLLM server with default settings.

> **Only use checkpoints you trust.** CRELAY allows Hugging Face and vLLM to run code that comes with a
> model (`trust_remote_code`).

## Messages

Search the output for the part shown here. The full messages contain more detail.

### Before the engine starts

**`was not written by CRELAY; refusing to replace it`**<br>
Another program has put a `sitecustomize.py` into the environment, and CRELAY does not overwrite it.
Use a separate environment for CRELAY.

**`instead of the worker hook`**<br>
This Python does not load CRELAY's hook. That is the case with the Python of Debian and Ubuntu. Use the
conda environment, or set `VLLM_ENABLE_V1_MULTIPROCESSING=0` and stay on one GPU.

**`the plan merges no layer`**<br>
The vote found nothing to merge in the layers you allowed. Allow more layers, or calibrate on other
prompts. In the second case, first delete the folder with the [kept votes](first-run.md#good-to-know),
or CRELAY uses the old ones again.

**`need features of equal length`**<br>
One of the calibration prompts has fewer than five tokens. Use longer prompts.

**`JSONDecodeError: Extra data`**<br>
The `--data` file has one object per line. It has to be a single JSON list.

**`Invalid --layers spec`**<br>
The layers have to be written in brackets, as pairs of first and last layer: `"[17,27]"` or
`"[20,26],[28,31]"`.

**`no plan passed down to`**<br>
No plan met the limits of the [planner's test](plans.md#test-a-plan-before-it-is-served). The message
names the layers that did the most harm. Protect them with `--hm-protect-layers`, or adjust the
limits. To serve the plan without the test, use `--no-hm-accept`; the `--hm-accept=off` in the message
does not work.

**`holds cached votes, without a reduction target applied`**<br>
The folder given to `--hm-load-config` contains votes and not a plan. See
[Where plans come from](plans.md#where-plans-come-from).

**`holds weights refitted to`**<br>
A refitted model was used without its plan or with another one. Add
`--hm-enable --hm-load-config FOLDER/crelay_refit.json`.

### While the engine starts

If the start fails, the last line only says `Engine core initialization failed`. The reason is further
up: search for the first `failed to start` and read on from there.

**`JSONDecodeError: Expecting value`**, after `(_report_usage_worker)`<br>
This one does no harm, and a merged run normally shows it. Only the report about its use that vLLM sends
to its developers has failed; the merge and the results are fine. With `VLLM_NO_USAGE_STATS=1` in front
of the command, vLLM sends no report and the message is gone.

**`VLLM_ATTENTION_BACKEND=TRITON_ATTN`**<br>
The variable that selects the right attention kernel is missing. Put it in front of the command, as in
the examples.

**`were never seen by CRELAY's patched __init__`**<br>
The model belongs to a family that CRELAY does not support. See [Models](models.md).

**`is less than desired GPU memory utilization`**<br>
Another program uses part of the GPU's memory, and CRELAY asks vLLM to take 95% of it, or 85% in the
table scripts. Close the other program, or name a share that is still free, for example
`--gpu-mem-util 0.8`. In the table scripts the option is called `--gpu-memory`.

**`larger than the available KV cache memory`**<br>
The model accepts longer prompts than the cache can hold. Lower `--max-model-len`; the message names
the largest value that fits.

**`The KV cache specs for the same layer are different across workers`**<br>
With several GPUs, a layer was merged to a different number of heads on each. Use one GPU, or
`--hm-layer-choice measured`, which is [not part of the paper](measured-layers-and-refit.md).

**`straddles TP rank boundaries`**<br>
The plan was made for another number of GPUs. Let the command line make a new one with the
`--tensor-parallel-size` you want to serve with. The table scripts make plans for one GPU only.

## Other questions

**How do I see that the merge is really active?** Look for `[CRELAY-HM] verified`, which is printed
once per GPU after the model has been loaded, or for `[serve] merge verified` in the log of a table
script's job. Both lines count the merged layers. A run that cannot confirm the merge stops.

**Two runs give slightly different votes or accuracies.** That is normal. The accuracy can change a
little even if you repeat the same command. Another GPU, batch size or number format also changes the
last digits of the calculations, and a vote can tip over. If you need exactly the same plan again, make
one that [can be loaded](plans.md#where-plans-come-from).

**Something is wrong with CRELAY itself.** Please open an
[issue](https://github.com/oteomamo/CRELAY/issues) with the command, the complete output and the name of
your GPU.
