# Merge plans

A merge plan says, for every layer, how many KV heads remain and which heads share an entry. It is a
small set of JSON files without any weights. You can keep a plan, serve it again without calibrating
and load it in your own program. CRELAY can also test a new plan before it serves it.

## Where plans come from

| Made by | Saved in | Can be loaded again |
|---|---|---|
| the [table scripts](tables.md) | `plans/` in the script's output folder, for example `runs/table2/plans/` | yes |
| `--hm-layer-choice measured` | `.bench_cfg/<model>_measured<percent>_<code>/` | yes |
| `--hm-plan` | `.bench_cfg/<model>_plan<percent>/` | yes |
| `--hm-refit FOLDER` | `FOLDER/crelay_refit.json` | yes, together with the model in that folder |
| `--hm-dynamic` | `CRELAY/config/<model>_<task>/` | no, see below |

The folder of `--hm-dynamic` holds votes and not a plan: the target has not been applied to them yet.
Repeat the same command instead. It finds the votes and does not vote again.

The folder of `--hm-plan` is named only after the model and the percentage. A later run that ends at the
same percentage replaces it, even with another plan, so copy a plan that you want to keep.

The three rows in the middle use methods that are not part of the paper:
[measured layers and refit](measured-layers-and-refit.md) and the
[planner](#test-a-plan-before-it-is-served).

For a plan that can be loaded and needs none of these additions, run the calibration step of a table
script. It calibrates on five questions from PIQA, not on a file of your own; for a plan from your own
prompts, use [`--hm-plan`](#test-a-plan-before-it-is-served), and add `--no-hm-accept` if you do not
want its test. The script takes any [supported model](models.md), and `--settings` is the target in
percent:

```sh
python reproduce/table2.py \
  --models Qwen/Qwen3-1.7B --settings 10 --stage calibrate
```

The last line of its output names the folder of the plan. The examples below call it `PLAN_FOLDER`.

## Serve a saved plan

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id Qwen/Qwen3-1.7B --max-model-len 4096 \
  --lmeval-task piqa --evaluate --max-batch 32 \
  --hm-enable --hm-load-config PLAN_FOLDER
```

No options for calibration or a target are needed, because the plan has settled both. CRELAY checks
that the plan fits the model's number of layers and KV heads. It cannot tell apart two models of the
same shape, so keep plans and models together.

## The format

A plan can also be a single JSON file, which is handy for writing one by hand. This one is for a model
with four layers of eight KV heads:

```json
{
  "per_layer_k": [8, 8, 8, 3],
  "clusters": {"3": [[0, 2, 5], [1, 4], [3, 6, 7]]},
  "meta": {"H_kv": 8}
}
```

| Key | Meaning |
|---|---|
| `per_layer_k` | the number of KV heads each layer keeps, one entry per layer |
| `clusters` | the groups of every layer that is merged; each KV head appears in exactly one group |
| `meta` | optional; with `H_kv`, CRELAY refuses the plan for a model with another number of KV heads |

In a folder, the same information is split into `per_layer_k.json`, one `layer_<i>_out_cluster.json`
per merged layer, and `meta.json`.

## Use a plan in your own program

The command line measures accuracy and speed but does not show what the model writes. To work with a
merged model, load the plan before you create the vLLM engine:

```python
import os

os.environ["VLLM_ATTENTION_BACKEND"] = "TRITON_ATTN"
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from transformers import AutoConfig
from CRELAY.cli.vllm_hm import install_vllm_hm_patch, load_frozen_plan

model, plan = "Qwen/Qwen3-1.7B", "PLAN_FOLDER"

config = AutoConfig.from_pretrained(model).get_text_config()
layers, heads = config.num_hidden_layers, config.num_key_value_heads
per_layer_k, folder, _ = load_frozen_plan(plan, H_kv=heads, n_layers=layers)
install_vllm_hm_patch(
    per_layer_k, folder, uniform_k=None, H_kv=heads, n_layers=layers)

from vllm import LLM, SamplingParams

llm = LLM(model, max_model_len=4096, enforce_eager=True)
question = [{"role": "user", "content": "Name three uses of a paper clip."}]
answer = llm.chat(question, SamplingParams(temperature=0, max_tokens=300))
print(answer[0].outputs[0].text)
```

The two variables have to be set before vLLM is imported. The second one keeps the engine in the same
process, so the program needs no special structure. Look for the line that begins with
`[CRELAY-HM] verified`: it confirms that the plan has been applied.

**Read the answers before you use a plan.** Ask the unmerged model the same questions and compare. The
paper does not measure text that the model writes freely, so begin with a small reduction, such as the
10% above, and go further only as long as you like what you read.

- One program can serve one plan. For the unmerged model, run the program again without the call to
  `install_vllm_hm_patch`.
- For Ministral and Gemma-3, also pass `disable_hybrid_kv_cache_manager=True` to `LLM` and read
  about their [sliding windows](models.md#models-with-sliding-windows).
- For a refitted model, `model` is the refitted folder and `plan` is the `crelay_refit.json` in it.

## Test a plan before it is served

> **Not part of the paper.** The planner below is an addition to the paper's method.

With `--hm-plan`, CRELAY makes a plan, compares the merged with the unmerged model on a few prompts that
were not used for calibration, and only serves the plan if the two stay close enough:

```sh
VLLM_ATTENTION_BACKEND=TRITON_ATTN python -m CRELAY.cli.vllm_hm \
  --model-id Qwen/Qwen3-1.7B --max-model-len 4096 \
  --data prompts.json --max-batch 32 \
  --hm-enable --hm-plan --hm-target-reduction 0.20
```

The first three prompts are used for the calibration and the next four for the comparison, so the file
needs at least seven. The one from [First run](first-run.md#4-use-your-own-prompts) has only three, so
add more. With fewer than seven, the comparison uses what is left. If nothing is left, the plan is
served without a comparison, and the log shows a warning. `--hm-dynamic-prompts` and
`--hm-holdout-prompts` change these numbers.

Two more cases in which a plan is served although it has not passed:

- **Without a target.** If you leave out `--hm-target-reduction`, a plan that fails is served all the
  same, with only a warning in the log.
- **With a saved plan.** The planner tests only plans that it makes itself. Together with
  `--hm-load-config`, `--hm-plan` is ignored.

| What is compared | Option | Limit |
|---|---|---|
| how far the probabilities of the next token move (KL divergence; 0 means not at all) | `--hm-accept-kl` | at most 0.05 |
| how often both models prefer the same next token | `--hm-accept-top1` | at least 0.95 |
| how much worse the merged model predicts the text | `--hm-accept-nll` | at most 0.02, which is 2% worse than the original |

If a plan misses a limit, CRELAY lowers the target and tests again. Each new target is at least five
percentage points below what the last plan removed. After four attempts, or below 5%, CRELAY gives up:
it names the layers that did the most harm and stops. With `--hm-backoff-exhausted` you can have it
serve the last plan or the unmerged model instead.

The limits are strict round numbers, not measured recommendations. The command above may therefore end
without a plan. A plan that fails can still do well on your task. One that passes can still fail on a
long document, because the test reads only the first 512 tokens of each prompt
(`--hm-accept-max-length` changes this) and all three figures are averages. Read the values and adjust
the limits to your needs.

The planner also spreads the reduction differently. Instead of filling the target from the last layer
towards the first, it takes heads from all layers it may merge, by default the deepest 40%, in
proportion to what the vote would remove in each. A layer can therefore end up with a number of heads
that no vote has named.
