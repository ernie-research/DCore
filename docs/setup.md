# Setup

[README](../README.md) · [Demo](../demo/spec_race/README.md) · [Evaluation](evaluation.md) · [Training](training.md)

Run installation and GPU workloads on Linux. The build scripts use Linux utilities and CUDA; native macOS execution is not supported by this setup.

## Hardware and environment

| Workload | Configuration |
| --- | --- |
| Serial demo / small evaluation | One compatible NVIDIA GPU; target, drafter, KV cache, and CUDA graphs must fit together |
| Parallel demo | One GPU per selected method, including the target-only baseline; eight for all methods |
| Paper evaluation | Eight single-GPU NVIDIA H800 replicas; concurrency is specified per replica |
| Training | Provided recipes are configured for eight GPUs; inspect the selected recipe before changing GPU count |

The reference CUDA 12 software stack uses Python 3.12.13, PyTorch 2.9.1, CUDA 12.8, Transformers 5.8.1, and FlashInfer 0.6.12. Use the SGLang submodule pinned by this repository, which contains the serving changes used here. Record its commit when reporting results; package version strings alone do not identify the fork.

Minimum VRAM for the single-GPU examples has not been measured. GPU count alone does not determine whether a workload fits. Contributions with exact GPU models, VRAM, commands, and results are welcome through the [reproduction and hardware report](https://github.com/ernie-research/DCore/issues/new?template=3-reproduction.yaml).

## Install

Prerequisites: Git, Bash 4 or newer, a working NVIDIA driver and CUDA toolkit (`nvidia-smi` and `nvcc`), and `uv` on `PATH`. The builder downloads dependencies and compiles the serving kernels.

```bash
git clone --recurse-submodules https://github.com/ernie-research/DCore.git
cd DCore
bash build_env.sh cu12

export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/dcore"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
```

`build_env.sh` also installs missing Rust/protobuf build tools, caches kernel build dependencies, and writes environment exports to `~/.bashrc`. The explicit exports above make the current shell ready immediately. Re-activate the environment in each new shell.

The builder supports `cu12` and `cu13` (or automatic selection from `nvcc` when no argument is supplied):

| Build option | Configured CUDA architectures | Usage |
| --- | --- | --- |
| `cu12` | SM 90 | Reference H800 path |
| `cu13` | SM 90, 100, 120 | Alternative build; validate on your hardware |

These architecture lists describe the current build configuration, not a tested compatibility matrix. GPUs with a different compute capability require corresponding kernel/build support; changing CUDA versions alone may not be sufficient.

If you cloned without submodules:

```bash
git submodule update --init --recursive
```

To rebuild the kernel:

```bash
REBUILD_SGLANG_KERNEL=1 bash build_env.sh cu12
```

## Check the environment

```bash
python --version
python -c "import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0))"
python -c "import sglang, fastapi, uvicorn, aiohttp; print('Serving and demo imports OK')"
git submodule status third_party/sglang
```

If a manually constructed environment is missing the demo's web dependencies:

```bash
uv pip install --python "$PYTHON" fastapi uvicorn aiohttp
```

Use the supplied lockfile and submodule for reproduction. Installing a different SGLang release can change method support and performance.

## Downloads and remote access

The Quick Start explicitly enables Hugging Face access with `HF_HUB_OFFLINE=0`; evaluation also uses `HF_DATASETS_OFFLINE=0`. The demo and evaluation shell launchers otherwise default to offline mode. After models and datasets are cached, you can opt into offline operation.

For a GPU server accessed over SSH, forward the demo port from your local machine:

```bash
ssh -L 8099:127.0.0.1:8099 user@your-gpu-server
```

Then open [localhost:8099](http://127.0.0.1:8099) locally. See the [FAQ](faq.md) for common first-run errors.
