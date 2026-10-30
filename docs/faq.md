# Frequently Asked Questions

[README](../README.md) · [Setup](setup.md) · [Evaluation](evaluation.md)

## Do I need to train a model first?

No. The [released checkpoints](../README.md#pretrained-models) work with the corresponding Qwen3 target. The demo and direct evaluation commands can fetch the public weights. Training data is needed only for training.

## Can I run this on one GPU?

The demo supports serial execution with `GPUS=0`, and the evaluation CLI supports one replica with `--dp-size 1`. The target, drafter, KV cache, and CUDA graphs must all fit on that device. The paper used H800 GPUs; minimum VRAM and compatibility with other GPUs have not been established for the Quick Start. See [Setup](setup.md#hardware-and-environment) before building.

A saved demo recording can be replayed without running GPU inference. You need an existing recording and the demo's Python environment; this does not generate new outputs.

## Which checkpoint should I try first?

Start with DCore for Qwen3-4B, budget 8, and temperature `0:0`. Match the drafter to the target model. These drafter checkpoints are not standalone chat models.

A budget of 16 can accept more tokens per step, but throughput also depends on the work per step. Compare both budgets on your workload. EAGLE-3 reuses the same weights and changes decoding parameters at runtime. DSpark's checkpoint block sizes 7 and 15 correspond to verification budgets 8 and 16.

## Are these the original authors' released checkpoints?

The collection contains checkpoints trained for this study, including our retrained versions of six existing methods. For the original implementations and releases, follow [Acknowledgments](../README.md#acknowledgments). The controlled study retains each method's defining components and training recipe while aligning the settings described in the paper.

## Why are downloads failing or the demo saying a checkpoint is missing?

First confirm Hugging Face is reachable. The shell launchers default to offline mode; use `HF_HUB_OFFLINE=0` for first-use model downloads and `HF_DATASETS_OFFLINE=0` for uncached evaluation datasets. `SPEC_RACE_USE_RELEASED=1` tells the demo to use public weights even if local training outputs exist.

The demo's initial availability display checks local files and cache only. A dim row can become available after the first run downloads its weights. For explicit local downloads, see [Evaluation](evaluation.md#download-weights-explicitly-optional).

## Why does a launcher look for `.venv/bin/python`?

The builder installs into `~/.venvs/dcore`. Set `UV_PROJECT_ENVIRONMENT` and `PYTHON` in the current shell as shown in [Setup](setup.md#install); activating an environment alone does not necessarily set the variables consumed by the launchers.

## Why does evaluation say it cannot find my checkpoint?

The `eval/` scripts search `outputs/Qwen3-{4B,8B}/recipe-level/` by default. Downloaded weights and newly trained checkpoints may be elsewhere. Set `CHECKPOINT` to their repository-relative directory, or pass the directory directly through `--draft-model` to `python -m specbench.cli run`. See [Evaluation](evaluation.md#existing-evaluation-launchers).

## Why is my TPS different from the paper?

Check the target and drafter versions, budget, target/draft temperatures, GPU, serving fork, precision, attention backend, concurrency, prompt set, generation cap, and warmup settings. Compare the same throughput metric: request-level TPS at concurrency 1 is different from aggregate wall-clock throughput across replicas.

The small example uses eight prompts and a 128-token cap. It is intended to check installation and evaluation, so its TPS is not directly comparable to the full benchmark. Sampled outputs and repeated timings also vary. The [reproduction guide](evaluation.md#reproduce-the-paper-settings) explains repeat averaging and baseline normalization.

## Why does a rerun finish immediately?

The evaluator resumes completed work. Use a new `--run-dir` when changing configuration. To deliberately rerun an identical configuration, review `python -m specbench.cli run --help` and the `--no-resume` option; keep separate directories if you want to compare runs.

## What should I include when asking for help?

Include the repository and SGLang commits, GPU model and VRAM, Python/PyTorch/CUDA versions, target and drafter IDs, budget, temperatures, exact command, and relevant log excerpt. The [issue templates](https://github.com/ernie-research/DCore/issues/new/choose) guide you through these fields. Remove access tokens and private prompt data from logs before posting.
