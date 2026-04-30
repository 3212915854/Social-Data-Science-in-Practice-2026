"""Runtime-only full-tier cost confirmation for FINd fast vs pHash.

This script intentionally avoids the full-tier ``tracemalloc`` pass used by
``bench/scaling.py`` because that pass did not finish locally for FINd fast.
It preserves the same image tiers, deterministic samples, timing scope, and
JSON shape needed for the public full-tier scaling sensitivity check.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

from bench.harness import (
    RESULTS_DIR,
    SEED,
    TIER_N_VALUES,
    BenchmarkBlocker,
    deterministic_sample,
    implementation_hash_fn,
    platform_metadata,
    tier_image_paths,
    utc_timestamp,
    write_blocker,
    write_json,
)

IMPLEMENTATIONS = ("fast", "imagehash")
DEFAULT_RESULTS_DIR = RESULTS_DIR / "full_cost_confirmation_r3"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run runtime-only full-tier cost confirmation."
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    try:
        payloads = run_confirmation(
            warmup=args.warmup,
            reps=args.reps,
            results_dir=args.results_dir,
        )
    except BenchmarkBlocker as exc:
        path = write_blocker("full_cost_confirmation", str(exc))
        print(f"blocked: {path}")
        return 2

    fast = payloads["fast"]["measurements"][-1]["median_s"]
    phash = payloads["imagehash"]["measurements"][-1]["median_s"]
    print(
        "full_cost_confirmation "
        f"n={payloads['fast']['measurements'][-1]['n']} "
        f"fast_median_s={fast:.6f} "
        f"phash_median_s={phash:.6f} "
        f"phash_speed_advantage={fast / phash:.2f}x"
    )
    return 0


def run_confirmation(
    *,
    warmup: int,
    reps: int,
    results_dir: Path,
) -> dict[str, dict[str, Any]]:
    if warmup < 0:
        raise BenchmarkBlocker("warmup must be >= 0")
    if reps < 1:
        raise BenchmarkBlocker("reps must be >= 1")

    results_dir.mkdir(parents=True, exist_ok=True)
    payloads = {
        implementation: _run_implementation(
            implementation=implementation,
            warmup=warmup,
            reps=reps,
            results_dir=results_dir,
        )
        for implementation in IMPLEMENTATIONS
    }
    write_cost_compare_full(results_dir, payloads)
    return payloads


def _run_implementation(
    *,
    implementation: str,
    warmup: int,
    reps: int,
    results_dir: Path,
) -> dict[str, Any]:
    hash_fn = implementation_hash_fn(implementation)
    paths = tier_image_paths("full")
    n_values = [n for n in TIER_N_VALUES["full"] if n <= len(paths)]
    measurements: list[dict[str, Any]] = []

    payload: dict[str, Any] = {
        "implementation": implementation,
        "comparator": "pHash" if implementation == "imagehash" else None,
        "tier": "full",
        "tier_image_count": len(paths),
        "n_values": n_values,
        "warmup": warmup,
        "repetitions": reps,
        "seed": SEED,
        "measurement_scope": (
            "runtime only: file I/O, image decode, and hash computation; "
            "full-tier tracemalloc skipped after the standard scaling path "
            "exceeded 35 minutes without producing a FINd-fast artifact"
        ),
        "memory_scope": "not measured by this full-tier runtime confirmation",
        "measurements": measurements,
        "timestamp": utc_timestamp(),
        **platform_metadata(),
    }
    output_path = results_dir / f"{implementation}_scaling.json"

    for n in n_values:
        sample = deterministic_sample(paths, n, seed=SEED)
        timings = measure_runtime_only(hash_fn, sample, warmup=warmup, reps=reps)
        measurements.append({"n": n, **timings, "peak_mb": None})
        payload["timestamp"] = utc_timestamp()
        write_json(output_path, payload)
        print(
            f"{implementation} full n={n} "
            f"median_s={timings['median_s']:.6f} "
            f"iqr_s={timings['iqr_s']:.6f}",
            flush=True,
        )

    return payload


def measure_runtime_only(
    hash_fn: Any,
    sample: list[Path],
    *,
    warmup: int,
    reps: int,
) -> dict[str, float]:
    warmup_items = sample[: min(warmup, len(sample))]
    for path in warmup_items:
        hash_fn(path)

    timings = []
    for _ in range(reps):
        start = time.perf_counter()
        for path in sample:
            hash_fn(path)
        timings.append(time.perf_counter() - start)

    return {
        "median_s": float(statistics.median(timings)),
        "iqr_s": float(_iqr(timings)),
    }


def _iqr(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    ordered = sorted(values)
    midpoint = len(ordered) // 2
    if len(ordered) % 2:
        lower = ordered[:midpoint]
        upper = ordered[midpoint + 1 :]
    else:
        lower = ordered[:midpoint]
        upper = ordered[midpoint:]
    return float(statistics.median(upper) - statistics.median(lower))


def write_cost_compare_full(
    results_dir: Path,
    payloads: dict[str, dict[str, Any]],
) -> Path:
    fast = payloads["fast"]
    phash = payloads["imagehash"]
    fast_by_n = {row["n"]: row for row in fast["measurements"]}
    phash_by_n = {row["n"]: row for row in phash["measurements"]}
    common_ns = sorted(set(fast_by_n) & set(phash_by_n))

    report_tier_ratio = _report_tier_ratio()
    full_ratio = fast_by_n[common_ns[-1]]["median_s"] / phash_by_n[common_ns[-1]][
        "median_s"
    ]
    lower = report_tier_ratio * 0.8
    upper = report_tier_ratio * 1.2
    within_band = lower <= full_ratio <= upper

    path = results_dir / "cost_compare_full.md"
    lines = [
        "# Full-Tier Cost Confirmation",
        "",
        "- Tier: full (`data/meme_full/`, 55,972 images).",
        f"- Warm-up images: {fast['warmup']}.",
        f"- Timed repetitions: {fast['repetitions']}.",
        "- Scope: runtime only, including file I/O, image decode, and hash "
        "computation.",
        "- Memory note: full-tier `tracemalloc` was skipped after the standard "
        "`bench/scaling.py` path exceeded 35 minutes without writing a FINd-fast "
        "artifact; memory evidence remains the dev/report-tier evidence already "
        "reported elsewhere.",
        "",
        "| N | FINd fast median s | pHash median s | pHash speed advantage |",
        "|---:|---:|---:|---:|",
    ]
    for n in common_ns:
        ratio = fast_by_n[n]["median_s"] / phash_by_n[n]["median_s"]
        lines.append(
            f"| {n} | {fast_by_n[n]['median_s']:.6f} | "
            f"{phash_by_n[n]['median_s']:.6f} | {ratio:.2f}x |"
        )
    lines.extend(
        [
            "",
            f"- Report-tier ratio at N=2,070: {report_tier_ratio:.2f}x.",
            f"- Full-tier ratio at N=55,972: {full_ratio:.2f}x.",
            f"- +/-20% report-tier band: [{lower:.2f}x, {upper:.2f}x].",
            f"- Verdict: {'within' if within_band else 'outside'} the +/-20% band.",
            "",
            "This is a scaling confirmation, not a replacement for full memory "
            "profiling.",
        ]
    )
    path.write_text("\n".join(lines) + "\n")
    return path


def _report_tier_ratio() -> float:
    fast = json.loads((RESULTS_DIR / "fast_scaling.json").read_text())
    phash = json.loads((RESULTS_DIR / "imagehash_scaling.json").read_text())
    fast_final = fast["measurements"][-1]["median_s"]
    phash_final = phash["measurements"][-1]["median_s"]
    return float(fast_final / phash_final)


if __name__ == "__main__":
    raise SystemExit(main())
