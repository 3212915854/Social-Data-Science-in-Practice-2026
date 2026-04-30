# Benchmark Protocol

This document describes the benchmark protocol used for the FINd evaluation.
The image dataset is not included in this public repository. By default, the
benchmark harness looks for JPEGs in:

| Tier | Default path | Expected count | Use |
|---|---:|---:|---|
| dev | `data/meme_dev/` | 200 | smoke runs, CPU profiles, memory smoke checks |
| report | `data/meme_images/` | 2,070 | accuracy and cost claims |
| full | `data/meme_full/` | 55,972 | bounded full-scale runtime confirmation |

The paths can be overridden with `FINDB_DATA_ROOT`, `FINDB_DEV_PATH`,
`FINDB_REPORT_PATH`, `FINDB_FULL_PATH`, or `MEME_DATA_PATH` for the report
tier. Filenames must follow `XXXX_YYYYYYYY.jpg`; the four-digit prefix is
used as the family label for accuracy evaluation.

## Runtime Measurement

- Timer: `time.perf_counter()`.
- Scope: wall-clock process time, including image open/decode and hashing.
- Execution: single process and single thread.
- Input order: deterministic sorted paths sampled with random seed 42 when a
  subset is required.
- Cache policy: no hash-result cache; every timed repetition computes hashes
  from image paths.
- Warm-up: one unrecorded run over 10 images for standard report-tier runs.
- Repetitions: five timed runs for report-tier scaling.
- Aggregation: median seconds and IQR seconds.

The full-tier confirmation in `bench/results/full_cost_confirmation_r3/` uses
`warmup=1` and `reps=3` because a five-repetition full-tier run would exceed
the local time budget. It is a scaling check, not a replacement for the
report-tier protocol.

## Memory Measurement

- Tool: `tracemalloc`.
- Reported value: peak Python heap during the same hashing scope used for
  runtime measurement.
- Unit: MiB, stored as `peak_mb`.

The report includes a dev-tier memory smoke comparison and a report-tier
FINd-fast vs pHash memory comparison. Full-tier memory profiling did not
complete locally.

## CPU Profiling

- Tool: `cProfile`, summarized with `pstats`.
- Workload: hash all dev-tier images.
- Sort order: cumulative time.
- Public artifacts: `bench/results/baseline_cpu_top20.txt`,
  `bench/results/fast_cpu_top20.txt`, and
  `bench/results/speedup_table.md`.

## Reproducibility Contract

The harness exposes:

```python
measure(fn, inputs, *, warmup, reps) -> dict
```

The returned dict contains:

- `median_s`
- `iqr_s`
- `peak_mb`

Result JSON files include the implementation name, tier, N values, warm-up
count, repetition count, Python version, platform string, CPU string, and
timestamp. Canonical outputs are listed in `bench/results/README.md`.

## Canonical Commands

Run these from the repository root after placing the dataset under `data/` or
setting the path environment variables described above:

```bash
python -m bench.profile_cpu --impl baseline --tier dev --limit 200
python -m bench.profile_cpu --impl fast --tier dev --limit 200
python -m bench.profile_memory --impl baseline --tier dev --limit 10
python -m bench.profile_memory --impl fast --tier dev --limit 10
python -m bench.scaling --impl fast --tier report --warmup 10 --reps 5
python -m bench.scaling --impl imagehash --tier report --warmup 10 --reps 5
python -m bench.accuracy
python -m bench.length_ablation
python -m bench.robustness --sample-size 100
python -m bench.full_cost_confirmation --warmup 1 --reps 3
python scripts/generate_figures.py
```
