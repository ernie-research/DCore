# DCore: Train, Compare, and Reproduce Speculative Decoding

[![arXiv](https://img.shields.io/badge/arXiv-2610.24993-b31b1b.svg)](https://arxiv.org/abs/2610.24993)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-DCore-FFD21E?logo=huggingface&logoColor=white)](https://huggingface.co/collections/ernie-research/dcore)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue.svg)](LICENSE)

**Training and evaluation code for seven speculative decoding methods, with 26 released drafter checkpoints and an interactive comparison demo.**

[Paper](https://arxiv.org/abs/2610.24993) · [Demo](#demo) · [Quick Start](#quick-start) · [Models](#pretrained-models) · [Reproduction](#reproduce-the-paper) · [Citation](#citation)

Use DCore, EAGLE-3, DFlash, DFlare, D-PACE, Domino, and DSpark with Qwen3-4B or Qwen3-8B in a common SGLang runtime. Start from released weights, compare methods, or train your own drafter with the provided recipes.

This is the code release for **[When Does Better Acceptance Pay? A Controlled Study of Speculative Decoding](https://arxiv.org/abs/2610.24993)**.

## Demo

Watch the methods generate on the same prompt, with accepted draft tokens highlighted. The demo records each run and replays the methods side by side from a common start time; live runs also support one GPU in serial mode.

https://github.com/user-attachments/assets/0ad6f343-343d-44a2-9c13-20b9651deb3c

## News

- **2026-10-30**: We have released the full training, inference, and evaluation code, along with [all trained drafter checkpoints](https://huggingface.co/collections/ernie-research/dcore). Automated environment setup, data preparation utilities, and ready-to-run scripts are provided to facilitate reproduction of our experiments.

## Quick Start

**No training or training-data preparation is needed to try the released checkpoints.** Run the commands below from a Linux machine with a compatible NVIDIA GPU.

| What you want to do | Entry point | GPU requirements |
| --- | --- | --- |
| Try the interactive demo | Steps below | One GPU in serial mode; enough memory for the target, drafter, and runtime |
| Evaluate released weights | [Small evaluation](docs/evaluation.md#small-evaluation-with-released-weights) | One GPU with `--dp-size 1` |
| Reproduce the paper's evaluation setup | [Reproduction guide](docs/evaluation.md#reproduce-the-paper-settings) | Eight single-GPU replicas in the reported setup |
| Train a drafter | [Training guide](docs/training.md) | Provided training recipes are configured for eight GPUs |

The reference experiments used NVIDIA H800 GPUs. Minimum VRAM for the single-GPU examples has not been measured; see [hardware and environment details](docs/setup.md#hardware-and-environment).

### 1. Install

```bash
git clone --recurse-submodules https://github.com/ernie-research/DCore.git
cd DCore
bash build_env.sh cu12

# Set the environment in this shell as well as activating it.
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/dcore"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
```

The reference setup uses Python 3.12 and CUDA 12.8. Install `uv` and the CUDA toolkit before building. For CUDA 13, architecture coverage, or build troubleshooting, see [Setup](docs/setup.md).

### 2. Run the demo on one GPU

```bash
HF_HUB_OFFLINE=0 SPEC_RACE_USE_RELEASED=1 GPUS=0 \
  bash demo/spec_race/run_demo.sh
```

Open [localhost:8099](http://127.0.0.1:8099). Start with **Qwen3-4B → budget 8 → temperature `0:0`**, select **DCore** and the target-only baseline, and click **Run live**. Missing weights download on first use. After the run, click **Replay race**. You can add the other methods to the comparison later.

For an eight-GPU parallel run, use `GPUS=0-7`. See the [Demo guide](demo/spec_race/README.md) for remote access, recordings, and replaying saved runs without a GPU.

### 3. Run a small evaluation

After installation, this command uses the public model IDs directly and runs eight GSM8K prompts on one GPU:

```bash
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 CUDA_VISIBLE_DEVICES=0 \
python -m specbench.cli run --harness sglang --method dcore \
  --target-model Qwen/Qwen3-4B \
  --draft-model wingchiuloong/DCore-Qwen3-4B-Budget8 \
  --datasets gsm8k:8 --dp-size 1 --concurrencies 1 \
  --temperature 0 --top-k 1 --speculative-draft-temperature 0 \
  --max-new-tokens 128 --warmup-max-new-tokens 128 --cuda-graph-max-bs 4 \
  --run-dir outputs/quickstart/dcore-qwen3-4b-b8

python -m specbench.cli report --run-dir outputs/quickstart/dcore-qwen3-4b-b8
```

Read `report.md` in the run directory for tokens/s and acceptance length. This short run checks the evaluation path; the 128-token cap and eight prompts differ from the paper's evaluation. The [evaluation guide](docs/evaluation.md) adds a matched target-only baseline, explicit weight downloads, a real archived result, and full experiment settings.

## Pretrained Models

**For a first run:** use **DCore + Qwen3-4B + budget 8**, as in the examples above. Choose a checkpoint that matches both your target model and verification budget; larger budgets should be evaluated on your own workload.

All checkpoints below were trained for this study under its controlled protocol. The EAGLE-3, DFlash, DFlare, D-PACE, Domino, and DSpark entries are our retrained versions; the original projects are credited in [Acknowledgments](#acknowledgments). These are drafter weights and require the corresponding [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) or [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) target model.

The [DCore collection on Hugging Face](https://huggingface.co/collections/ernie-research/dcore) contains all **26 released drafter checkpoints**, covering seven methods, two target models, and verification budgets of 8 and 16.

| Drafter | Qwen3-4B, B=8 | Qwen3-4B, B=16 | Qwen3-8B, B=8 | Qwen3-8B, B=16 |
| --- | --- | --- | --- | --- |
| **DCore (ours)** | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-Qwen3-4B-Budget8) | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-Qwen3-4B-Budget16) | [Checkpoint](https://huggingface.co/ernie-research/DCore-Qwen3-8B-Budget8) | [Checkpoint](https://huggingface.co/ernie-research/DCore-Qwen3-8B-Budget16) |
| EAGLE-3 | [Shared checkpoint](https://huggingface.co/wingchiuloong/DCore-EAGLE3-Qwen3-4B) | [Shared checkpoint](https://huggingface.co/wingchiuloong/DCore-EAGLE3-Qwen3-4B) | [Shared checkpoint](https://huggingface.co/ernie-research/DCore-EAGLE3-Qwen3-8B) | [Shared checkpoint](https://huggingface.co/ernie-research/DCore-EAGLE3-Qwen3-8B) |
| DFlash | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-DFlash-Qwen3-4B-Budget8) | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-DFlash-Qwen3-4B-Budget16) | [Checkpoint](https://huggingface.co/ernie-research/DCore-DFlash-Qwen3-8B-Budget8) | [Checkpoint](https://huggingface.co/ernie-research/DCore-DFlash-Qwen3-8B-Budget16) |
| DFlare | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-DFlare-Qwen3-4B-Budget8) | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-DFlare-Qwen3-4B-Budget16) | [Checkpoint](https://huggingface.co/ernie-research/DCore-DFlare-Qwen3-8B-Budget8) | [Checkpoint](https://huggingface.co/ernie-research/DCore-DFlare-Qwen3-8B-Budget16) |
| D-PACE | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-DPace-Qwen3-4B-Budget8) | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-DPace-Qwen3-4B-Budget16) | [Checkpoint](https://huggingface.co/ernie-research/DCore-DPace-Qwen3-8B-Budget8) | [Checkpoint](https://huggingface.co/ernie-research/DCore-DPace-Qwen3-8B-Budget16) |
| Domino | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-Domino-Qwen3-4B-Budget8) | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-Domino-Qwen3-4B-Budget16) | [Checkpoint](https://huggingface.co/ernie-research/DCore-Domino-Qwen3-8B-Budget8) | [Checkpoint](https://huggingface.co/ernie-research/DCore-Domino-Qwen3-8B-Budget16) |
| DSpark | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-DSpark-Qwen3-4B-Budget8) | [Checkpoint](https://huggingface.co/wingchiuloong/DCore-DSpark-Qwen3-4B-Budget16) | [Checkpoint](https://huggingface.co/ernie-research/DCore-DSpark-Qwen3-8B-Budget8) | [Checkpoint](https://huggingface.co/ernie-research/DCore-DSpark-Qwen3-8B-Budget16) |

**EAGLE-3 shares one checkpoint per target model across both budgets**; its decoding tree is configured at inference time. The other methods have separate budget-8 and budget-16 checkpoints. Qwen3-4B checkpoints are hosted under `wingchiuloong`, and Qwen3-8B checkpoints under `ernie-research`.

The demo resolves these models through its [checkpoint registry](demo/spec_race/registry.py). For direct downloads and local checkpoint evaluation, see [Evaluation](docs/evaluation.md#download-weights-explicitly-optional).

## Reproduce the Paper

The [reproduction guide](docs/evaluation.md#reproduce-the-paper-settings) covers the ten benchmarks, three target/draft temperature settings (`0:0`, `1:0`, `1:1`), verification budgets, and concurrency experiments. It also explains which settings to match before comparing throughput.

- [Evaluate released weights and inspect results](docs/evaluation.md)
- [Train with the released target-generated datasets](docs/training.md)
- [Regenerate the training data](docs/training.md#regenerating-the-data-yourself-optional)
- [Record and replay method comparisons](demo/spec_race/README.md)

## Training

After [setting up the environment](docs/setup.md), download the target model and launch a training recipe. The matching training dataset downloads automatically on first use.

```bash
bash scripts/download_target_models.sh qwen3-8b
./train.sh qwen3-8b dcore --budget 16 --gpus 8 --no-wandb
./train.sh --list
```

See [Training](docs/training.md) for all recipes, data preparation, configuration options, and checkpoint locations.

## FAQ and Contributing

See the [FAQ](docs/faq.md) for hardware requirements, checkpoint selection, downloads, and throughput comparisons.

We welcome reproducible bug reports, hardware compatibility results, target-model integrations, and benchmark contributions. See [Contributing](CONTRIBUTING.md) for useful starting points, or [open an issue](https://github.com/ernie-research/DCore/issues/new/choose). English is preferred so more people can participate; concise reports in Chinese are welcome too.

## Citation

If you find our paper or this repository useful for your research, please consider citing:

```bibtex
@misc{long2026doesbetteracceptancepay,
  title={When Does Better Acceptance Pay? A Controlled Study of Speculative Decoding},
  author={Yongchao Long and Chunrui Zheng and Yuxuan Zhou and Guangkun Nie and Tian-Chi Ma and Chao Pang and Shuohuan Wang and Yuchen Ding and Xianbin Wen and Dianhai Yu and Junyuan Shang and Yuxi Zhou and Shenda Hong},
  year={2026},
  eprint={2610.24993},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2610.24993}
}
```

Machine-readable citation metadata is available in [CITATION.cff](CITATION.cff).

## Acknowledgments

Our implementation is built on [SpecForge](https://github.com/sgl-project/SpecForge) (MIT License) and [SGLang](https://github.com/sgl-project/sglang). This repository keeps SpecForge's training and evaluation framework and adds DCore and the other drafters on top of it, together with the full data pipeline. If you use this code, please also consider citing SpecForge (see the upstream repository). We thank their authors and maintainers for the training and serving foundations of this work.

We also thank the following projects, whose open-source implementations informed our training and evaluation code:

- [EAGLE](https://github.com/SafeAILab/EAGLE) for EAGLE-3.
- [DFlash](https://github.com/z-lab/dflash).
- [D-PACE](https://github.com/Lucas-TY/D-PACE).
- [AngelSlim](https://github.com/Tencent/AngelSlim) for DFlare.
- [Domino](https://github.com/jianuo-huang/Domino).
- [DeepSpec](https://github.com/deepseek-ai/DeepSpec) for DSpark.
