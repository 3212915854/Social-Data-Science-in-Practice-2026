"""Shared benchmark harness.

Assumptions: benchmark functions accept one input item at a time, and the
measured scope includes loading/decoding image paths inside that function.
Warm-up is one unrecorded pass over the first ``warmup`` inputs.
"""

from __future__ import annotations

import importlib
import json
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import tracemalloc
from collections.abc import Callable, Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SEED = 42
RESULTS_DIR = Path("bench/results")
DATA_ROOT = Path(os.environ.get("FINDB_DATA_ROOT", "data"))
# Public releases do not redistribute the image dataset. These environment
# hooks keep the recorded protocol reproducible without hard-coding a local
# machine path.
TIER_PATHS = {
    "dev": Path(os.environ.get("FINDB_DEV_PATH", DATA_ROOT / "meme_dev")),
    "report": Path(
        os.environ.get(
            "FINDB_REPORT_PATH",
            os.environ.get("MEME_DATA_PATH", DATA_ROOT / "meme_images"),
        )
    ),
    "full": Path(os.environ.get("FINDB_FULL_PATH", DATA_ROOT / "meme_full")),
}
TIER_N_VALUES = {
    "dev": [10, 50, 200],
    "report": [10, 50, 200, 1000, 2070],
    "full": [10, 50, 200, 1000, 2070, 55972],
}


class BenchmarkBlocker(RuntimeError):
    """Raised when a benchmark cannot run because a dependency is absent."""


def measure(
    fn: Callable[[Any], Any],
    inputs: Iterable[Any],
    *,
    warmup: int,
    reps: int,
) -> dict[str, float]:
    """Measure median runtime, runtime IQR, and peak traced heap.

    Runtime and memory are measured in separate passes: the timed repetitions
    avoid ``tracemalloc`` overhead, then one additional traced pass reports
    peak Python heap for the same workload.
    """
    items = list(inputs)
    if not items:
        raise ValueError("measure() requires at least one input")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if reps < 1:
        raise ValueError("reps must be >= 1")

    warmup_items = items[: min(warmup, len(items))]
    if warmup_items:
        _run_once(fn, warmup_items)

    timings = []
    for _ in range(reps):
        start = time.perf_counter()
        _run_once(fn, items)
        elapsed = time.perf_counter() - start
        timings.append(elapsed)

    tracemalloc.start()
    _run_once(fn, items)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "median_s": float(statistics.median(timings)),
        "iqr_s": float(_iqr(timings)),
        "peak_mb": float(peak / (1024 * 1024)),
    }


def _run_once(fn: Callable[[Any], Any], inputs: Sequence[Any]) -> None:
    for item in inputs:
        fn(item)


def _iqr(values: Sequence[float]) -> float:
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
    return statistics.median(upper) - statistics.median(lower)


def utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp for result metadata."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def cpu_string() -> str:
    """Return the local CPU model string when the platform exposes it."""
    if sys.platform == "darwin":
        try:
            result = subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                check=True,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip() or platform.processor()
        except (OSError, subprocess.CalledProcessError):
            return platform.processor()
    return platform.processor() or platform.machine()


def platform_metadata() -> dict[str, str]:
    """Return benchmark metadata required by ``bench/protocol.md``."""
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "cpu": cpu_string(),
    }


def tier_image_paths(tier: str) -> list[Path]:
    """Return sorted JPEG paths for a declared benchmark tier."""
    try:
        root = TIER_PATHS[tier]
    except KeyError as exc:
        raise BenchmarkBlocker(f"unknown tier: {tier}") from exc
    if not root.exists():
        raise BenchmarkBlocker(f"tier path does not exist: {root}")
    paths = sorted(root.glob("*.jpg"))
    if not paths:
        raise BenchmarkBlocker(f"tier path has no JPEG images: {root}")
    return paths


def deterministic_sample(
    paths: Sequence[Path],
    n: int,
    *,
    seed: int = SEED,
) -> list[Path]:
    """Sample paths with deterministic seed 42, preserving growing prefixes."""
    if n > len(paths):
        raise BenchmarkBlocker(f"requested {n} images from only {len(paths)} paths")
    shuffled = list(paths)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:n]


def implementation_hash_fn(implementation: str) -> Callable[[Path], Any]:
    """Load a benchmark hash function, or raise a blocker with context."""
    if implementation in {"baseline", "fast"}:
        module_name = f"findb.{implementation}"
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            raise BenchmarkBlocker(
                f"{module_name} is not importable; implement it before benchmarking"
            ) from exc
        hash_image = getattr(module, "hash_image", None)
        if hash_image is None:
            raise BenchmarkBlocker(f"{module_name}.hash_image is missing")
        return lambda path: hash_image(str(path))

    if implementation == "imagehash":
        try:
            import imagehash
            from PIL import Image
        except ImportError as exc:
            raise BenchmarkBlocker(
                "imagehash and Pillow are required for the pHash comparator"
            ) from exc

        def phash_image(path: Path) -> Any:
            with Image.open(path) as image:
                return imagehash.phash(image)

        return phash_image

    raise BenchmarkBlocker(f"unknown implementation: {implementation}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write stable, indented JSON to a result path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_blocker(name: str, message: str, *, details: Sequence[str] = ()) -> Path:
    """Persist a non-traceback blocker report for unavailable benchmarks."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{name}_blocked.md"
    lines = ["# Benchmark Blocked", "", message, ""]
    if details:
        lines.append("## Details")
        lines.append("")
        lines.extend(f"- {detail}" for detail in details)
        lines.append("")
    path.write_text("\n".join(lines))
    return path
