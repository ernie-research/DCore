# Contributing to DCore

Thanks for helping make speculative decoding easier to use and reproduce. Bug reports, documentation improvements, hardware reports, target-model integrations, and benchmark contributions are welcome.

English is preferred so the wider community can participate. Concise reports in Chinese are welcome too; commands, logs, and configuration details help regardless of language.

## Where to start

- **Improve a first-run instruction:** report the failing command and what fixed it.
- **Test a GPU configuration:** share the exact hardware, build settings, peak memory if measured, and result files through a [reproduction and hardware report](https://github.com/ernie-research/DCore/issues/new?template=3-reproduction.yaml).
- **Add a target or method:** open a [feature request](https://github.com/ernie-research/DCore/issues/new?template=2-feature-request.yaml) describing checkpoint availability and the training/serving changes required.
- **Add a benchmark:** document its source, split, prompt formatting, sample count, and generation settings.
- **Fix a bug:** include a minimal reproduction and check the affected behavior.

For usage questions, use the [question template](https://github.com/ernie-research/DCore/issues/new?template=4-question.yaml). Search existing issues first so related reports stay together.

## Development workflow

1. Follow [Setup](docs/setup.md) and keep the pinned SGLang submodule.
2. Make a focused change and update any affected usage examples.
3. Run checks appropriate to the change. Documentation-only edits need link and command checks; model, serving, or training changes need relevant tests and, when behavior or performance changes, an actual GPU run.
4. Open a pull request explaining the problem, the resulting behavior, and what you validated. State any hardware or validation limits.

The repository uses pre-commit for formatting and basic checks. In the project environment:

```bash
uv pip install --python "$PYTHON" pre-commit
pre-commit run --files README.md
```

Replace `README.md` with the files you changed. Existing tests live in [`tests/`](tests/); run the relevant subset rather than treating the entire GPU-dependent suite as a prerequisite for a documentation edit.

## Reporting performance or reproduction results

Include:

- Repository commit and SGLang submodule commit (`git rev-parse HEAD` and `git submodule status third_party/sglang`).
- GPU model/count/VRAM, driver, CUDA, Python, PyTorch, and FlashInfer versions.
- Target and drafter repository IDs/revisions or checkpoint paths; specify whether weights are from this release, an original project, or your own training.
- Verification budget, both temperatures, precision, concurrency per replica, replica count, datasets, prompt counts, and generation cap.
- Exact command, warmup settings, individual repeats, and aggregation rule.
- The relevant `manifest.json`, `results.jsonl`, and serving-log excerpt. Remove private paths, hostnames, access tokens, and private prompts before sharing.

For a speedup claim, include a target-only baseline measured with matching settings. Keep request-level TPS, wall-clock throughput, acceptance length, and memory usage clearly identified. Report measured values; leave unavailable measurements marked as such.

See [Evaluation](docs/evaluation.md) for commands and the expected result files. The paper's sampled-target tables use means over repeats; distinguish those from fastest-repeat summaries.

## Changes to upstream components

DCore builds on SpecForge and a pinned SGLang fork. Identify whether a change belongs in the training library, evaluation code, or serving fork, and preserve the existing license notices and attribution. If a contribution changes the serving submodule, link the corresponding fork commit or pull request so reviewers can inspect both parts.
