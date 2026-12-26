# Installation

## What you need

| Part | Requirement |
|---|---|
| **System** | Linux |
| **GPU** | an NVIDIA GPU of the Ampere generation or newer (compute capability 8.0 and up), because most models run in bfloat16; cards newer than the H100 may need changes to CRELAY's code |
| **Driver** | a recent NVIDIA driver; the packages bring their own CUDA 12.8 libraries, but not the driver |
| **GPU memory** | enough for the unmerged model; 24 GB for a model with 8 billion parameters |
| **Python** | 3.11 |
| **C compiler** | `gcc` or `clang`, which the attention kernel needs the first time it runs |
| **Disk** | about 10 GB for the packages, plus the models you download |

CRELAY is made for vLLM 0.11.0 and installs exactly this version, because it replaces parts of vLLM's
attention layers while vLLM runs.

## With conda

This is the recommended way. It installs Python 3.11, vLLM, lm-eval and CRELAY in the versions they
were tested with:

```sh
git clone https://github.com/oteomamo/CRELAY.git
cd CRELAY
conda env create -f environment.yml
conda activate CRELAY
```

## With pip

In an environment with Python 3.11:

```sh
git clone https://github.com/oteomamo/CRELAY.git
cd CRELAY
pip install -r requirements.txt
pip install -e .
```

Install both, in this order. The second command alone would also work out a set of packages, but only
vLLM's version is fixed there, and the newest versions of the others may not fit together.

> **Python from Debian or Ubuntu.** CRELAY's attention kernel, the part that runs on the GPU, also
> needs the Python headers (`python3.11-dev`). In addition, that Python prevents CRELAY's hook from
> loading, so set `VLLM_ENABLE_V1_MULTIPROCESSING=0` and stay on one GPU.
> [Inside vLLM](inside-vllm.md#how-it-reaches-the-engine-process) explains why. The conda environment
> needs neither.

## Check it

```sh
python -c "import lm_eval.models.vllm_causallms, CRELAY.cli.vllm_hm"
python -c "import vllm; print(vllm.__version__)"
```

The first line should end without an error, the second should print `0.11.0`. Both may show a few log
lines before that. Neither looks for the C compiler, so make sure that `gcc --version` or
`clang --version` works, too.

## Access to models

Models are downloaded from the Hugging Face Hub the first time you use them. For some of them, such as
Llama and Gemma, you have to request access on the model's page and log in once:

```sh
hf auth login
```

The Qwen models need neither, so the [first run](first-run.md) uses one of them.

## What the files are for

| File | Contents |
|---|---|
| `environment.yml` | the conda environment: Python 3.11, then the two entries below |
| `requirements.txt` | the exact versions CRELAY was tested with |
| `pyproject.toml` | the package itself and the names of the packages it needs |

## Removing CRELAY

A merged run started from the command line leaves a small file called `sitecustomize.py` in the
environment. It does nothing outside CRELAY runs. Remove the conda environment and it is gone, or
delete it by hand as described in [Inside vLLM](inside-vllm.md#how-it-reaches-the-engine-process).
