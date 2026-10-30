# Evaluation and Reproduction

[README](../README.md) · [Setup](setup.md) · [Training](training.md) · [FAQ](faq.md)

Run these Bash examples from the repository root after completing [Setup](setup.md). Released weights can be evaluated without preparing training data or running training.

## Small evaluation with released weights

Start with Qwen3-4B, DCore, budget 8, and greedy decoding. This example runs a target-only baseline and DCore sequentially on GPU 0, using the same eight GSM8K prompts and a 128-token generation cap.

```bash
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
export CUDA_VISIBLE_DEVICES=0

# Keep the same workload and serving settings for both methods.
quick_args=(
  --harness sglang --target-model Qwen/Qwen3-4B
  --datasets gsm8k:8 --dp-size 1 --concurrencies 1
  --temperature 0 --top-k 1
  --max-new-tokens 128 --warmup-max-new-tokens 128
  --cuda-graph-max-bs 4
)

python -m specbench.cli run "${quick_args[@]}" \
  --method baseline --run-dir outputs/quickstart/dcore-qwen3-4b-b8

python -m specbench.cli run "${quick_args[@]}" \
  --method dcore --draft-model wingchiuloong/DCore-Qwen3-4B-Budget8 \
  --speculative-draft-temperature 0 \
  --run-dir outputs/quickstart/dcore-qwen3-4b-b8

python -m specbench.cli report \
  --run-dir outputs/quickstart/dcore-qwen3-4b-b8 \
  --baseline-dir outputs/quickstart/dcore-qwen3-4b-b8
```

Both methods write to the same run directory so the Markdown report can join DCore with its baseline. The public target, drafter, and dataset download on first use. The small sample and short output cap check that the pipeline works; they do not reproduce the paper's measurements or provide a meaningful accuracy estimate. Initial downloads and kernel compilation can take longer than the measured generation itself.

Each run directory contains:

| File or directory | What to inspect |
| --- | --- |
| `report.md` | Acceptance length, tokens/s, and speedup when a baseline is provided |
| `results.jsonl` | Raw metrics for each method, dataset, concurrency, and repeat |
| `manifest.json` | Run configuration, environment, and code metadata |
| `responses/` | Per-sample generated responses |
| `logs/` | Serving logs, including startup errors |

`accept_length` counts committed tokens per verification step, including the bonus token. At concurrency 1, the reported `tokens_per_second` is the request-level throughput metric; `extra.wall_toks_per_s` is a separate wall-clock throughput measurement across replicas. Compare like-for-like metrics.

Runs resume by default. Use a **new `--run-dir` whenever you change sampling, prompt count, token cap, budget, or serving settings**; resume checks do not cover every configuration change.

## Download weights explicitly (optional)

For predictable local paths, download the target and drafter before evaluation:

```bash
HF_HUB_OFFLINE=0 python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download("Qwen/Qwen3-4B", local_dir="cache/models/Qwen3-4B")
snapshot_download(
    "wingchiuloong/DCore-Qwen3-4B-Budget8",
    local_dir="cache/models/DCore-Qwen3-4B-Budget8",
)
PY
```

Then replace `--target-model` with `cache/models/Qwen3-4B` and `--draft-model` with `cache/models/DCore-Qwen3-4B-Budget8` in the commands above. Use new run directories for the local-path runs. Download links for every method and budget are in [Pretrained Models](../README.md#pretrained-models).

For offline evaluation, also pre-cache the selected dataset. For the example above:

```bash
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 python - <<'PY'
from datasets import load_dataset

ds = load_dataset("openai/gsm8k", "main", split="test")
ds.save_to_disk("cache/dataset/gsm8k")
PY
```

## Recorded reference result

This is a field excerpt from an **archived research run**, not output from the small example above. It evaluates DCore with Qwen3-4B, budget 8, target/draft temperatures `0:0`, all 1,319 GSM8K prompts, and a 2,048-token cap. The run used eight NVIDIA H800 replicas with one concurrent request per replica, bf16, FlashInfer, and CUDA graphs.

```json
{
  "method": "dcore",
  "dataset": "gsm8k",
  "tokens_per_second": 923.1541722292461,
  "accept_length": 6.172095843764091,
  "num_samples": 1319,
  "concurrency": 1,
  "repeat": 1,
  "temperature": 0.0,
  "max_new_tokens": 2048
}
```

Source run: `20260905_benchmarks/b8/t0/dt00/c1/results.jsonl`, checkpoint `epoch_3_step_264135`. The archived manifest records Python 3.12.13, PyTorch 2.9.1+cu128, Transformers 5.8.1, FlashInfer 0.6.12, and SGLang fork commit `45bcab132` (package string `0.5.15.dev44+gebc9e6a11`). These historical identifiers describe this record; use the current pinned submodule for the released code. Throughput varies with hardware and runtime revisions. The paper's [per-benchmark results](https://arxiv.org/abs/2610.24993) provide the wider comparison.

## Reproduce the paper settings

The paper uses Qwen3-4B and Qwen3-8B with thinking disabled, budgets 8 and 16, and three target/draft temperature pairs. Full evaluations use eight single-GPU replicas, bf16, FlashInfer, CUDA graphs, and a 2,048-token generation cap. Concurrency is specified **per replica**: `--dp-size 8 --concurrencies 1` means eight requests in flight globally. The harness applies the chat template with thinking disabled.

The following example expands the DCore/Qwen3-4B/budget-8 experiment to all ten benchmarks and all three temperature pairs. Download the local weights as above first. It runs both DCore and the target-only baseline at each setting. Change the output root if you run it with a different configuration.

```bash
export HF_HUB_OFFLINE=0
export HF_DATASETS_OFFLINE=0
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_FLASHINFER_VERIFY_ATTN_MODE=prepacked

paper_args=(
  --harness sglang --target-model cache/models/Qwen3-4B
  --datasets gsm8k:1319,math500:500,aime25:30,humaneval:164,mbpp:257,livecodebench:700,mt-bench:80,alpaca:500,arena-hard:500,swe-bench:300
  --dp-size 8 --concurrencies 1 --dtype bfloat16
  --attention-backend flashinfer --mem-fraction-static 0.8
  --max-new-tokens 2048 --warmup-requests 3 --warmup-max-new-tokens 1024
  --cuda-graph-max-bs 64 --skip-first-requests 1
)

for preset in 0:0 1:0 1:1; do
  target_t="${preset%:*}"
  draft_t="${preset#*:}"
  sampling=(--temperature "$target_t" --speculative-draft-temperature "$draft_t")
  if [[ "$target_t" == 0 ]]; then
    sampling+=(--top-k 1 --repeats 1)
  else
    sampling+=(--top-k -1 --top-p 1 --repeats 3 --speculative-use-rejection-sampling)
  fi
  run_root="outputs/reproduction/qwen3-4b/dcore-b8/t${target_t}-d${draft_t}"

  python -m specbench.cli run "${paper_args[@]}" "${sampling[@]}" \
    --method baseline --run-dir "$run_root"
  python -m specbench.cli run "${paper_args[@]}" "${sampling[@]}" \
    --method dcore --draft-model cache/models/DCore-Qwen3-4B-Budget8 \
    --run-dir "$run_root"
  python -m specbench.cli report --run-dir "$run_root" \
    --baseline-dir "$run_root"
done
```

For other methods, change both the method key and checkpoint. For budget 16, use its matching checkpoint. EAGLE-3 shares weights across budgets and needs explicit decoding parameters:

| Method | CLI `--method` | Budget 8 overrides | Budget 16 overrides |
| --- | --- | --- | --- |
| DCore / DFlash / DFlare / D-PACE / Domino | `dcore` / `dflash` / `dflare` / `dpace` / `domino` | Read from checkpoint | Read from checkpoint |
| DSpark | `dspark_markov` | Checkpoint block size 7, verification budget 8 | Checkpoint block size 15, verification budget 16 |
| EAGLE-3 chain | `eagle3` | `--spec-num-steps 7 --spec-eagle-topk 1 --spec-num-draft-tokens 8` | `--spec-num-steps 15 --spec-eagle-topk 1 --spec-num-draft-tokens 16` |
| EAGLE-3 tree | `eagle3_tree` | `--spec-num-steps 7 --spec-eagle-topk 4 --spec-num-draft-tokens 8` | `--spec-num-steps 7 --spec-eagle-topk 10 --spec-num-draft-tokens 16` |

EAGLE-3 tree decoding is excluded from the paper's `1:1` comparison. Training and demo commands use `dspark` and `eagle3`; the evaluation CLI uses the names in this table.

For the paper's sampled-target tables, average each benchmark's TPS and acceptance length over the three repeats in `results.jsonl`. Keep individual repeats when reporting variability. Some existing report/LaTeX helpers summarize TPS using the fastest repeat, so use the raw records for paper-style means. For example:

```bash
python - <<'PY'
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

path = Path("outputs/reproduction/qwen3-4b/dcore-b8/t1-d1/results.jsonl")
groups = defaultdict(list)
for line in path.read_text().splitlines():
    row = json.loads(line)
    if row["method"] == "dcore":
        groups[(row["method"], row["dataset"], row["concurrency"])].append(row)
for key, rows in sorted(groups.items()):
    print(key, "repeats=", len(rows),
          "mean TPS=", round(mean(r["tokens_per_second"] for r in rows), 2),
          "mean acceptance=", round(mean(r["accept_length"] for r in rows), 3))
PY
```

A speedup computed against the freshly measured per-dataset baseline can differ from the paper's tables, which use a shared target-only reference within each target/temperature block. Match the normalization as well as the underlying TPS before comparing speedup values.

### Existing evaluation launchers

The existing scripts are convenient for larger sweeps. They default to eight GPUs and look for trained checkpoints under `outputs/Qwen3-{4B,8B}/recipe-level/`. To use downloaded weights, pass an explicit **repository-relative** `CHECKPOINT` and the matching budget:

```bash
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 \
CHECKPOINT=cache/models/DCore-Qwen3-4B-Budget8 \
SKIP_BASELINE=0 TEMPERATURES=0 \
bash eval/run_eval_single.sh qwen3-4b dcore 8
```

`DATASETS`, `DP_SIZE`, `CUDA_VISIBLE_DEVICES`, and `SWEEP_ID` customize the workload, replica count, device pool, and output name. Set both `DP_SIZE=1` and `CUDA_VISIBLE_DEVICES=0` for a single-replica run. `PYTHON` must point to the environment from [Setup](setup.md). These launchers clean up existing `sglang serve` processes before running, so use them on a dedicated benchmark machine. The direct CLI examples above manage their own server processes.

The launchers expose target temperature via `TEMPERATURES`; use the direct CLI above to set the draft temperature explicitly, including `1:1` experiments. Training output paths under `outputs/perfectblend/` also need an explicit `CHECKPOINT`.

### Concurrency and SpecMix

[SpecMix](https://huggingface.co/datasets/wingchiuloong/specmix) contains 3,331 prompts mixed from the ten benchmarks, with a fixed shuffle. The concurrent launcher downloads it on first use and defaults to concurrency 64 per replica:

```bash
HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0 \
CHECKPOINT=cache/models/DCore-Qwen3-4B-Budget8 \
SKIP_BASELINE=0 TEMPERATURES=1,0 CONCURRENCIES=1,2,4,8,16,32,64 \
bash eval/run_eval_concurrent.sh qwen3-4b dcore 8
```

See the launcher's header for memory settings, warmup, generation caps, and workload controls. Compare throughput only at matched concurrency, GPU count, temperatures, model, checkpoint, and workload. Keep stage profiling disabled for headline throughput measurements; enable `ENABLE_PROFILE=1` in a separate diagnostic run.
