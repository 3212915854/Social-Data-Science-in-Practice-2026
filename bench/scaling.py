"""Scaling benchmark runner.

Assumptions: default report-tier runs follow ``bench/protocol.md`` exactly;
non-report tiers are smoke runs and declare their tier in every artifact.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from bench.harness import (
    RESULTS_DIR,
    SEED,
    TIER_N_VALUES,
    BenchmarkBlocker,
    deterministic_sample,
    implementation_hash_fn,
    measure,
    platform_metadata,
    tier_image_paths,
    utc_timestamp,
    write_blocker,
    write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FINd scaling benchmarks.")
    parser.add_argument("--tier", choices=sorted(TIER_N_VALUES), default="report")
    parser.add_argument(
        "--impl",
        choices=["baseline", "fast", "imagehash"],
        default="baseline",
        help="Implementation to benchmark; imagehash uses pHash.",
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    try:
        payload = run_scaling(
            implementation=args.impl,
            tier=args.tier,
            warmup=args.warmup,
            reps=args.reps,
            results_dir=args.results_dir,
        )
    except BenchmarkBlocker as exc:
        path = write_blocker(f"{args.impl}_scaling", str(exc))
        print(f"blocked: {path}")
        return 2

    print(
        f"{payload['implementation']} {payload['tier']} "
        f"largest_n={payload['measurements'][-1]['n']} "
        f"median_s={payload['measurements'][-1]['median_s']:.6f} "
        f"peak_mb={payload['measurements'][-1]['peak_mb']:.6f}"
    )
    return 0


def run_scaling(
    *,
    implementation: str,
    tier: str,
    warmup: int,
    reps: int,
    results_dir: Path,
) -> dict[str, Any]:
    hash_fn = implementation_hash_fn(implementation)
    paths = tier_image_paths(tier)
    n_values = [n for n in TIER_N_VALUES[tier] if n <= len(paths)]
    if not n_values:
        raise BenchmarkBlocker(
            f"no configured sample sizes fit tier {tier} with {len(paths)} images"
        )
    measurements = []

    for n in n_values:
        sample = deterministic_sample(paths, n, seed=SEED)
        result = measure(hash_fn, sample, warmup=warmup, reps=reps)
        measurements.append({"n": n, **result})

    payload: dict[str, Any] = {
        "implementation": implementation,
        "comparator": "pHash" if implementation == "imagehash" else None,
        "tier": tier,
        "tier_image_count": len(paths),
        "n_values": n_values,
        "warmup": warmup,
        "repetitions": reps,
        "seed": SEED,
        "timestamp": utc_timestamp(),
        "measurements": measurements,
        **platform_metadata(),
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / f"{implementation}_scaling.json"
    png_path = results_dir / f"{implementation}_scaling.png"
    write_json(json_path, payload)
    write_scaling_plot(payload, png_path)

    if implementation == "fast":
        write_speedup_table(results_dir)
    if implementation == "imagehash":
        write_cost_compare(results_dir)

    return payload


def write_scaling_plot(payload: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [row["n"] for row in payload["measurements"]]
    ys = [row["median_s"] for row in payload["measurements"]]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(xs, ys, marker="o", base=10)
    ax.set_xlabel("Number of images")
    ax.set_ylabel("Median runtime (s)")
    ax.set_title(f"{payload['implementation']} scaling ({payload['tier']})")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_speedup_table(results_dir: Path) -> Path | None:
    baseline = _read_result(results_dir / "baseline_scaling.json")
    fast = _read_result(results_dir / "fast_scaling.json")
    if baseline is None or fast is None or baseline["tier"] != fast["tier"]:
        return None

    baseline_by_n = {row["n"]: row for row in baseline["measurements"]}
    fast_by_n = {row["n"]: row for row in fast["measurements"]}
    common_ns = sorted(set(baseline_by_n) & set(fast_by_n))
    if not common_ns:
        return None

    path = results_dir / "speedup_table.md"
    lines = [
        "# FINd Speedup Table",
        "",
        f"- Tier: {baseline['tier']}",
        f"- Warm-up images: {fast['warmup']}",
        f"- Repetitions: {fast['repetitions']}",
        "",
        "| N | baseline median s | baseline IQR s | fast median s | "
        "fast IQR s | speedup |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for n in common_ns:
        base_row = baseline_by_n[n]
        fast_row = fast_by_n[n]
        speedup = base_row["median_s"] / fast_row["median_s"]
        lines.append(
            f"| {n} | {base_row['median_s']:.6f} | "
            f"{base_row['iqr_s']:.6f} | {fast_row['median_s']:.6f} | "
            f"{fast_row['iqr_s']:.6f} | {speedup:.2f}x |"
        )

    largest = common_ns[-1]
    largest_speedup = (
        baseline_by_n[largest]["median_s"] / fast_by_n[largest]["median_s"]
    )
    if baseline["tier"] == "report" and largest_speedup < 1.5:
        lines.extend(
            [
                "",
                "Result: REJECTED - no measurable speedup at N=2070.",
            ]
        )
    path.write_text("\n".join(lines) + "\n")
    return path


def write_cost_compare(results_dir: Path) -> Path | None:
    names = ["fast", "imagehash"]
    payloads = {
        name: _read_result(results_dir / f"{name}_scaling.json") for name in names
    }
    if any(payload is None for payload in payloads.values()):
        return None
    tiers = {payloads[name]["tier"] for name in names}
    if len(tiers) != 1:
        return None

    by_name = {
        name: {row["n"]: row for row in payloads[name]["measurements"]}
        for name in names
    }
    common_ns = sorted(set.intersection(*(set(rows) for rows in by_name.values())))
    if not common_ns:
        return None

    path = results_dir / "cost_compare.md"
    tier = next(iter(tiers))
    lines = [
        "# Cost Comparison",
        "",
        f"{tier.title()}-tier scaling uses `data/meme_images/` "
        f"({payloads['fast']['tier_image_count']:,} images), seed "
        f"{payloads['fast']['seed']}, {payloads['fast']['warmup']}-image "
        f"warmup, {payloads['fast']['repetitions']} timed repetitions, median "
        "plus IQR, and a timing scope that includes file I/O, image decode, "
        "and hash computation. Source files: `bench/results/fast_scaling.json` "
        "and `bench/results/imagehash_scaling.json`.",
        "",
        "The reference baseline is not included in the report-tier scaling table "
        "because the release comparison is FINd-fast against pHash. Before/after "
        "baseline evidence is reported separately in "
        "`bench/results/speedup_table.md` using the same 200-image dev CPU "
        "profile workload.",
        "",
        "| N | FINd fast median s | FINd fast IQR s | pHash median s | pHash IQR s | "
        "pHash speed advantage |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for n in common_ns:
        speed_advantage = (
            by_name["fast"][n]["median_s"] / by_name["imagehash"][n]["median_s"]
        )
        lines.append(
            f"| {n} | {by_name['fast'][n]['median_s']:.6f} | "
            f"{by_name['fast'][n]['iqr_s']:.6f} | "
            f"{by_name['imagehash'][n]['median_s']:.6f} | "
            f"{by_name['imagehash'][n]['iqr_s']:.6f} | {speed_advantage:.2f}x |"
        )
    largest_n = common_ns[-1]
    lines.extend(
        [
            "",
            "| implementation | tier | N | peak MB |",
            "|---|---|---:|---:|",
        ]
    )
    for name in names:
        peak = by_name[name][largest_n]["peak_mb"]
        label = "imagehash pHash" if name == "imagehash" else f"FINd {name}"
        lines.append(f"| {label} | {tier} | {largest_n} | {peak:.6f} |")
    path.write_text("\n".join(lines) + "\n")
    return path


def _read_result(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    import json

    return json.loads(path.read_text())


if __name__ == "__main__":
    raise SystemExit(main())
