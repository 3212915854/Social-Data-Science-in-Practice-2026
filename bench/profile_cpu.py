"""CPU profiling entry point.

Assumptions: dev-tier profiling hashes each image path independently and
includes file I/O plus image decode, matching the runtime benchmark scope.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import pstats
from pathlib import Path

from bench.harness import (
    RESULTS_DIR,
    BenchmarkBlocker,
    implementation_hash_fn,
    tier_image_paths,
    write_blocker,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile FINd CPU usage.")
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
        prof_path, table_path = run_profile(
            implementation=args.impl,
            tier=args.tier,
            limit=args.limit,
            results_dir=args.results_dir,
        )
    except BenchmarkBlocker as exc:
        path = write_blocker(f"{args.impl}_cpu", str(exc))
        print(f"blocked: {path}")
        return 2

    print(f"profile={prof_path} table={table_path}")
    return 0


def run_profile(
    *,
    implementation: str,
    tier: str,
    limit: int,
    results_dir: Path,
) -> tuple[Path, Path]:
    hash_fn = implementation_hash_fn(implementation)
    paths = tier_image_paths(tier)[:limit]
    if not paths:
        raise BenchmarkBlocker(f"no images selected for tier={tier}")

    profiler = cProfile.Profile()
    profiler.enable()
    for path in paths:
        hash_fn(path)
    profiler.disable()

    results_dir.mkdir(parents=True, exist_ok=True)
    prof_path = results_dir / f"{implementation}_cpu.prof"
    table_path = results_dir / f"{implementation}_cpu_top20.txt"
    profiler.dump_stats(str(prof_path))

    stream = io.StringIO()
    stats = pstats.Stats(profiler, stream=stream).strip_dirs().sort_stats("cumulative")
    stats.print_stats(20)
    table_path.write_text(stream.getvalue())
    return prof_path, table_path


if __name__ == "__main__":
    raise SystemExit(main())
