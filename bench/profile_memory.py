"""Memory profiling entry point.

Assumptions: the reported peak is Python heap tracked by ``tracemalloc`` for
the same file-I/O-plus-decode hashing scope used by runtime benchmarks.
"""

from __future__ import annotations

import argparse
import json
import tracemalloc
from pathlib import Path

from bench.harness import (
    RESULTS_DIR,
    BenchmarkBlocker,
    implementation_hash_fn,
    tier_image_paths,
    utc_timestamp,
    write_blocker,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile FINd Python heap usage.")
    parser.add_argument(
        "--impl",
        choices=["baseline", "fast", "imagehash"],
        default="baseline",
    )
    parser.add_argument("--tier", choices=["dev", "report", "full"], default="dev")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    try:
        peak_mb, artifact = run_profile(
            implementation=args.impl,
            tier=args.tier,
            limit=args.limit,
            results_dir=args.results_dir,
        )
    except BenchmarkBlocker as exc:
        path = write_blocker(f"{args.impl}_memory", str(exc))
        print(f"blocked: {path}")
        return 2

    print(f"peak_mb={peak_mb:.6f} artifact={artifact}")
    return 0


def run_profile(
    *,
    implementation: str,
    tier: str,
    limit: int,
    results_dir: Path,
) -> tuple[float, Path]:
    hash_fn = implementation_hash_fn(implementation)
    paths = tier_image_paths(tier)[:limit]
    if not paths:
        raise BenchmarkBlocker(f"no images selected for tier={tier}")

    tracemalloc.start()
    for path in paths:
        hash_fn(path)
    _, peak = tracemalloc.get_traced_memory()
    snapshot = tracemalloc.take_snapshot()
    tracemalloc.stop()

    peak_mb = peak / (1024 * 1024)
    results_dir.mkdir(parents=True, exist_ok=True)
    top_path = results_dir / f"{implementation}_mem_top10.txt"
    json_path = results_dir / f"{implementation}_memory.json"
    top_stats = snapshot.statistics("lineno")[:10]

    lines = [
        f"implementation: {implementation}",
        f"tier: {tier}",
        f"image_count: {len(paths)}",
        f"peak_mb: {peak_mb:.6f}",
        "",
        "Top 10 allocations by line:",
    ]
    for index, stat in enumerate(top_stats, start=1):
        frame = stat.traceback[0]
        lines.append(
            f"{index:2d}. {frame.filename}:{frame.lineno} "
            f"size={stat.size / 1024:.3f} KiB count={stat.count}"
        )
    top_path.write_text("\n".join(lines) + "\n")

    json_path.write_text(
        json.dumps(
            {
                "implementation": implementation,
                "tier": tier,
                "image_count": len(paths),
                "peak_mb": peak_mb,
                "timestamp": utc_timestamp(),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    if implementation == "fast":
        write_memory_compare(results_dir)
    return peak_mb, top_path


def write_memory_compare(results_dir: Path) -> Path | None:
    baseline = _read_memory(results_dir / "baseline_memory.json")
    fast = _read_memory(results_dir / "fast_memory.json")
    if baseline is None or fast is None or baseline["tier"] != fast["tier"]:
        return None

    delta = fast["peak_mb"] - baseline["peak_mb"]
    path = results_dir / "memory_compare.md"
    lines = [
        "# Memory Comparison",
        "",
        f"- Tier: {baseline['tier']}",
        f"- Images: {baseline['image_count']}",
        "",
        "| implementation | peak MB |",
        "|---|---:|",
        f"| FINd baseline | {baseline['peak_mb']:.6f} |",
        f"| FINd fast | {fast['peak_mb']:.6f} |",
        "",
        f"Delta: {delta:+.6f} MB "
        f"({'helped' if delta < 0 else 'hurt or unchanged'} memory).",
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def _read_memory(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


if __name__ == "__main__":
    raise SystemExit(main())
