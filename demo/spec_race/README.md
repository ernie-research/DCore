# Speculative Decoding Race Demo

Runs DFlash, DFlare, DPace, Domino, DSpark, EAGLE-3, DCore, and a target-only baseline on the same prompt with SGLang, shows each method's output token by token (accepted draft tokens are highlighted), and then replays all runs side by side from t=0 as a race.

- Targets: Qwen3-8B / Qwen3-4B (thinking disabled)
- Budgets: 8 / 16
- Temperature presets (target:draft): `0:0` (greedy), `1:0`, `1:1`

[Main README](../../README.md) · [Setup](../../docs/setup.md) · [Evaluation](../../docs/evaluation.md)

## Requirements

- One free GPU per method for parallel mode (default 8, including the target-only baseline), or a single GPU for serial mode. The target, drafter, and runtime must fit together; minimum VRAM has not been measured. See [hardware details](../../docs/setup.md#hardware-and-environment).
- The project environment from `build_env.sh` (or set `PYTHON=/path/to/python`); the demo also needs `fastapi`, `uvicorn`, and `aiohttp`.
- Draft checkpoints are downloaded from Hugging Face automatically; target models fall back to the official Qwen repos. Paths and repo ids live in `registry.py`.

## Run

From the repository root, after [installing the environment](../../docs/setup.md):

```bash
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/dcore"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
export PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
export HF_HUB_OFFLINE=0
export SPEC_RACE_USE_RELEASED=1
```

`HF_HUB_OFFLINE=0` enables first-use downloads; the launcher otherwise defaults to offline mode. `SPEC_RACE_USE_RELEASED=1` selects the public checkpoints even when local training outputs exist.

```bash
GPUS=0 bash demo/spec_race/run_demo.sh             # start here: single GPU, serial methods
GPUS=0-7 bash demo/spec_race/run_demo.sh           # eight GPUs in parallel
GPUS=auto bash demo/spec_race/run_demo.sh          # parallel if enough GPUs are free, else serial
```

Open [localhost:8099](http://127.0.0.1:8099). For a first run, choose **Qwen3-4B**, budget **8**, preset **0:0**, and **DCore** with the target-only baseline. Enter a prompt and click **Run live**. Add other methods when you are ready to compare them. When all methods finish, the run is saved to `demo/spec_race/recordings/`; click **Replay race** (or press `R`) to replay it, or load a saved recording later without a GPU.

For a remote server, forward the port with `ssh -L 8099:127.0.0.1:8099 <user>@<host>`. The web UI has no authentication, so only use `HOST=0.0.0.0` on a trusted network.

## Offline recording

Record races in batch while GPUs are free, then replay them anywhere:

```bash
GPUS=0 bash demo/spec_race/run_demo.sh record                            # all presets, methods, and prompts
GPUS=0 bash demo/spec_race/run_demo.sh record --model Qwen3-4B --budget 8 --presets 0:0 \
    --methods dflash dcore --prompt "Explain speculative decoding in three sentences."
```

Run `python -m demo.spec_race.app --help` or `python -m demo.spec_race.record --help` for all options.

## Troubleshooting

- **OOM at startup**: check available memory with `nvidia-smi` and existing SGLang processes with `pgrep -af sglang`. Release this demo's servers with **Free GPU**. Try Qwen3-4B, budget 8, and one selected drafter; inspect the serving log if it still does not fit.
- **Dim method rows before the first run**: availability checks are cache-only; selecting a method and running it can download the missing weights.
- **A method never becomes ready**: check `demo/spec_race/logs/<server>.log`.
- **Different outputs under `1:0` / `1:1`**: expected, since sampling paths differ per method; use `0:0` to compare speed on identical outputs.
