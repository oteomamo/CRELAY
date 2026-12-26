# Paper

**CRELAY: Composable KV-Head Consolidation for LLM Serving** has been accepted at ICAART 2027, the
International Conference on Agents and Artificial Intelligence. The link will be added here as soon
as the paper is available.

## How these pages relate to it

These pages are not a copy of the paper. They are written for people who want to run or change the
code: they follow an example of their own through the program, and they cover what a paper leaves out,
such as installation, options, error messages and the way the merge reaches vLLM. The experiments, the
comparison with other methods and the related work are in the paper only.

To measure the paper's tables on your own GPU, see [The paper's tables](tables.md).

| Part of the method | Explained in | Code |
|---|---|---|
| Watching the heads, the three rules, the two medians | [How it works](how-it-works.md) | `feature_vote.py`, `online_heads.py` and `dynamic_heads.py` in `CRELAY/sparsity/head_merge/`; for the settings `final` and `long`, `calibrate_final_query` in `reproduce/common.py` |
| Choosing layers for a target | [How it works](how-it-works.md) | `apply_target_reduction` in `CRELAY/cli/vllm_hm.py` |
| Merging keys and values while serving | [Inside vLLM](inside-vllm.md) | `vllm_worker_init.py` and `triton_hm_attention.py` in `CRELAY/sparsity/head_merge/` |
| Combining with token eviction | [Token eviction](token-eviction.md) | `CRELAY/sparsity/token_sparsity/snapkv_patch.py` and `reproduce/table3.py` |

## What this repository adds

Some parts of the code are not in the paper:

- The search for the layers that suffer least, and the refit of the merged layers. Both are off by
  default, and the table scripts label every result that was made with them; see
  [Measured layers and refit](measured-layers-and-refit.md).
- The planner behind `--hm-plan`, which tests a plan on held-out prompts before it is served. It is off
  by default, too; see [Merge plans](plans.md#test-a-plan-before-it-is-served).
- A fourth voting rule, `stability`. The command line uses it unless you name the rules yourself; see
  [Options](options.md#the-vote).

## Citation

Coming soon, together with the proceedings.
