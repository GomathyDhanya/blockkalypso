# Session 1 progress and handoff: research baseline

Branch: `research/session1-baseline`, cut from `main` at `21c9ee8` (2026-11-04,
"updated Milestone 3 Report"). Scope: **Session 1 only** (baseline,
instrumentation, cost-model validation, protocol). Phase 2 does not start
until the team reviews this branch.

Ground rules for this branch:

- The original optimizer and executor semantics are not changed. All new
  instrumentation is opt-in (off unless `KALYPSO_TRACE` is set) and is tested
  to give identical query results with it on or off.
- Historical results under `vllm/kalypso/benchmark/eval/results/` are never
  edited. New results go under `research/baseline/results/`.
- Any number not measured is marked **NOT EXECUTED**, never estimated.

## Status

| # | Step | Status | Where |
|---|---|---|---|
| 0 | Branch + this log | done | `research/PROGRESS.md` |
| 1 | Repository audit | done | `research/docs/BASELINE_AUDIT.md` |
| 2 | Environment and reproducibility audit | done | `research/docs/ENVIRONMENT.md` |
| 3 | Opt-in instrumentation + tests | done: executor telemetry + optimizer profiler (`research/baseline/instrumentation/optimizer_profile.py`) | `vllm/kalypso/telemetry.py`, hooks in `controller/`, `execution/`, `sem_ops/block_*`, `budget.py`; tests `vllm/kalypso/tests/test_telemetry.py` |
| 4 | CPU-only experiments (optimizer scaling, executor simulation) | done: `results/optimizer_scaling.jsonl` (all 3 families, d1-d6), `results/executor_simulation/summary.md` (real scheduler, simulated LLM) | `research/baseline/experiments/` |
| 5 | Cost-model validation on existing GPU results | analysis done, write-up next | `research/baseline/analysis/costmodel_validation.py` → `research/baseline/results/costmodel_validation/summary.md` |
| 6 | New GPU baseline runs (Modal) | done: 10/10 experiments (82.3 L40S min) + E3 rerun E3-load-v2 (38.5 min, valid); first E3 invalid | `research/baseline/results/gpu/research-session1/`, analysis `research/baseline/results/gpu_analysis/summary.md`, write-up `research/docs/BASELINE_RESULTS.md` |
| 7 | Protocol, hypotheses, results, manifest, final report | done: `research/docs/SESSION1_REPORT.md` (sections A-H) | `research/docs/` |

## How to pick this up

```bash
git fetch origin && git checkout research/session1-baseline
python -m venv .venv && .venv/bin/pip install torch -r requirements/common.txt pytest
.venv/bin/python -m pytest -q vllm/kalypso/tests      # 141 pass at the last checkpoint
```

Telemetry: set `KALYPSO_TRACE=/path/trace.jsonl` (and optionally
`KALYPSO_RUN_ID`) in the server's environment; every query appends events
(`query_start`, `plan_built`, `task_start/end`, `llm_call`, `block_eval`,
`scheduler_sample`, `query_end`, ...). See the module docstring.

## Open issues / notes for the next person

- GitHub is not linked in the cloud session that did this work; pushes go
  through Xen's Mac (git bundle → push). Modal runs also go through the Mac
  (`modal` CLI, profile on that machine).
- The cloud container cannot reach huggingface.co or stanfordnlp.github.io,
  so tokenizer-dependent and ContractNLI-dependent steps run on Modal only.
- Found while auditing: downstream block membership is not reproducible run
  to run (audit §4.6); planning uses an unseeded `random.sample` (§4.1).

## Commands (all from the repo root)

```bash
# CPU: optimizer scaling (about 15 min on 4 cores)
python -m research.baseline.experiments.optimizer_scaling --out research/baseline/results/optimizer_scaling.jsonl
# CPU: executor simulation (about 3 min; traces are large, only one sample is committed)
python -m research.baseline.experiments.executor_simulation --out research/baseline/results/executor_simulation
# Summarise any trace
python -m research.baseline.analysis.trace_summary TRACE.jsonl --json out.json
# CPU: cost-model validation on the committed GPU results (about 1 min)
python -m research.baseline.analysis.costmodel_validation --out research/baseline/results/costmodel_validation
# GPU (Modal): every Session 1 experiment, detached; then download and analyse
modal run --detach research/baseline/gpu/modal_baseline.py::launch
modal run research/baseline/gpu/modal_baseline.py::status
modal volume get blockkalypso-results research-session1 ./research/baseline/results/gpu/
python -m research.baseline.analysis.gpu_results research/baseline/results/gpu/research-session1 --out research/baseline/results/gpu_analysis
```

## Missing measurements

- None outstanding for Session 1. 3-stage pipelines added on 2026-12-01 as E4 (BASELINE_RESULTS.md §5a); a prompt-matched control for the per-tuple vs block quality gap is not run. E3 was rerun as E3-load-v2 (45/45 confirmed cache resets); the first E3 run is kept but invalid.

- Push state: origin has `9e9daf2` (2026-11-20 09:05 UTC); later commits pushed the same way.

## Commit log

| Commit | What |
|---|---|
| `41a3c20` | Branch + progress log |
| `ab03d8d` | Audit |
| `3d922dd` | Opt-in telemetry + tests |
| `a54c663` | Optimizer profiler, scaling experiment, cost-model validation, research workloads, Modal runner |
| `fbf9dbc` | Modal launcher spawns and returns |
| `ea6a4da` | E4 3-stage workload and Modal experiment (2026-12-01) |
| `085a1b9` | E4 raw GPU results |
| (next) | E4 analysis and write-up |
| (next) | Fix Modal import crash; executor simulation; trace summariser; full optimizer scaling |
