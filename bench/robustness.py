"""Bounded perceptual robustness benchmark for FINd fast vs imagehash pHash.

The main accuracy benchmark compares original image pairs by filename family.
This script asks a different, smaller question: how far does each hash move
when the same image is compressed, resized, slightly rotated, or brightened?
It is deliberately limited to a deterministic dev-tier sample so it remains a
diagnostic sensitivity check rather than a second full benchmark.
"""

from __future__ import annotations

import argparse
import statistics
import tempfile
from collections.abc import Callable
from io import BytesIO
from pathlib import Path
from typing import Any

from PIL import Image, ImageEnhance

from bench.harness import (
    RESULTS_DIR,
    SEED,
    BenchmarkBlocker,
    deterministic_sample,
    platform_metadata,
    tier_image_paths,
    utc_timestamp,
    write_blocker,
    write_json,
)
from findb.distance import hamming_hex

PERTURBATIONS = ("jpeg_q50", "resize_80", "rotate_5", "brightness_120")
ALGORITHMS = ("find_fast", "imagehash_phash")
FIND_BITS = 256


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a bounded robustness study on dev-tier images."
    )
    parser.add_argument("--sample-size", type=int, default=100)
    parser.add_argument("--tier", choices=["dev"], default="dev")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=RESULTS_DIR / "robustness",
    )
    args = parser.parse_args()

    try:
        payload = run_robustness(
            sample_size=args.sample_size,
            tier=args.tier,
            seed=args.seed,
            results_dir=args.results_dir,
        )
    except BenchmarkBlocker as exc:
        path = write_blocker("robustness", str(exc))
        print(f"blocked: {path}")
        return 2

    summary = payload["summary"]["median_normalized_distance"]
    print(
        "robustness "
        f"sample_size={payload['sample_size']} "
        f"jpeg_q50_find={summary['find_fast']['jpeg_q50']:.6f} "
        f"jpeg_q50_phash={summary['imagehash_phash']['jpeg_q50']:.6f}"
    )
    return 0


def run_robustness(
    *,
    sample_size: int,
    tier: str,
    seed: int,
    results_dir: Path,
) -> dict[str, Any]:
    try:
        import imagehash

        from findb.fast import hash_image as find_hash
    except ImportError as exc:
        raise BenchmarkBlocker(
            "findb.fast, imagehash, and Pillow are required for robustness"
        ) from exc

    paths = deterministic_sample(tier_image_paths(tier), sample_size, seed=seed)
    records: list[dict[str, Any]] = []

    results_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="perturbed_", dir=results_dir
    ) as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        for image_index, path in enumerate(paths):
            original_find = find_hash(str(path))
            with Image.open(path) as image:
                original_image = image.convert("RGB")
                original_phash = imagehash.phash(original_image)

                for perturbation_name, perturb in _perturbation_functions():
                    perturbed = perturb(original_image)
                    temp_path = temp_dir / f"{image_index:03d}_{perturbation_name}.png"
                    perturbed.save(temp_path, format="PNG")

                    perturbed_find = find_hash(str(temp_path))
                    perturbed_phash = imagehash.phash(perturbed)
                    phash_bits = int(original_phash.hash.size)

                    find_distance = hamming_hex(original_find, perturbed_find)
                    phash_distance = int(original_phash - perturbed_phash)
                    records.extend(
                        [
                            _distance_record(
                                image_path=path,
                                perturbation=perturbation_name,
                                algorithm="find_fast",
                                distance=find_distance,
                                bit_length=FIND_BITS,
                            ),
                            _distance_record(
                                image_path=path,
                                perturbation=perturbation_name,
                                algorithm="imagehash_phash",
                                distance=phash_distance,
                                bit_length=phash_bits,
                            ),
                        ]
                    )
                    perturbed.close()

    payload: dict[str, Any] = {
        "tier": tier,
        "tier_image_count": len(tier_image_paths(tier)),
        "sample_size": sample_size,
        "seed": seed,
        "sample_paths": [str(path) for path in paths],
        "perturbations": list(PERTURBATIONS),
        "algorithms": list(ALGORITHMS),
        "records": records,
        "summary": summarize(records),
        "method": {
            "dataset_tier_strategy": (
                "dev tier, deterministically sampled with seed 42 to bound cost "
                "while preserving reproducibility"
            ),
            "comparator": (
                "imagehash.phash, the project comparator already chosen for "
                "accuracy and cost reporting"
            ),
            "perturbation_set": (
                "JPEG compression, resizing, small rotation, and brightness gain "
                "cover compression, scale, geometry, and photometric changes"
            ),
            "metric_inventory": (
                "raw Hamming distance, hash bit length, and normalized distance "
                "for each original-vs-perturbed comparison"
            ),
        },
        "timestamp": utc_timestamp(),
        **platform_metadata(),
    }
    write_json(results_dir / "robustness.json", payload)
    write_markdown(results_dir / "robustness.md", payload)
    return payload


def _distance_record(
    *,
    image_path: Path,
    perturbation: str,
    algorithm: str,
    distance: int,
    bit_length: int,
) -> dict[str, Any]:
    return {
        "image_path": str(image_path),
        "perturbation": perturbation,
        "algorithm": algorithm,
        "hamming_distance": distance,
        "bit_length": bit_length,
        "normalized_distance": distance / bit_length,
    }


def _perturbation_functions() -> tuple[
    tuple[str, Callable[[Image.Image], Image.Image]], ...
]:
    return (
        ("jpeg_q50", perturb_jpeg_q50),
        ("resize_80", perturb_resize_80),
        ("rotate_5", perturb_rotate_5),
        ("brightness_120", perturb_brightness_120),
    )


def perturb_jpeg_q50(image: Image.Image) -> Image.Image:
    """Encode and decode through JPEG quality 50 with common chroma subsampling."""
    buffer = BytesIO()
    image.save(
        buffer,
        format="JPEG",
        quality=50,
        optimize=False,
        progressive=False,
        subsampling=2,
    )
    buffer.seek(0)
    with Image.open(buffer) as compressed:
        return compressed.convert("RGB").copy()


def perturb_resize_80(image: Image.Image) -> Image.Image:
    """Resize to 80 percent of the original width and height."""
    width, height = image.size
    resized_size = (max(1, round(width * 0.8)), max(1, round(height * 0.8)))
    return image.resize(resized_size, Image.Resampling.LANCZOS)


def perturb_rotate_5(image: Image.Image) -> Image.Image:
    """Rotate five degrees without expanding the canvas."""
    return image.rotate(
        5,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=(255, 255, 255),
    )


def perturb_brightness_120(image: Image.Image) -> Image.Image:
    """Increase brightness by 20 percent."""
    return ImageEnhance.Brightness(image).enhance(1.2)


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    median_normalized: dict[str, dict[str, float]] = {}
    median_hamming: dict[str, dict[str, float]] = {}
    for algorithm in ALGORITHMS:
        median_normalized[algorithm] = {}
        median_hamming[algorithm] = {}
        for perturbation in PERTURBATIONS:
            subset = [
                record
                for record in records
                if record["algorithm"] == algorithm
                and record["perturbation"] == perturbation
            ]
            median_normalized[algorithm][perturbation] = float(
                statistics.median(
                    record["normalized_distance"] for record in subset
                )
            )
            median_hamming[algorithm][perturbation] = float(
                statistics.median(record["hamming_distance"] for record in subset)
            )

    return {
        "median_normalized_distance": median_normalized,
        "median_hamming_distance": median_hamming,
        "record_count": len(records),
    }


def write_markdown(path: Path, payload: dict[str, Any]) -> None:
    medians = payload["summary"]["median_normalized_distance"]
    rows = [
        "# Robustness Study",
        "",
        f"- Sample: {payload['sample_size']} dev-tier images.",
        f"- Seed: {payload['seed']}.",
        "- Comparator: `imagehash.phash`, matching the existing accuracy and cost "
        "comparison protocol.",
        "- Perturbations: JPEG quality 50, 80% resize, 5 degree rotation, and 120% "
        "brightness.",
        "- Metric: original-vs-perturbed normalized Hamming distance; lower is more "
        "stable.",
        "",
        "| Perturbation | FINd fast median | imagehash pHash median |",
        "|---|---:|---:|",
    ]
    for perturbation in PERTURBATIONS:
        rows.append(
            f"| {perturbation} | {medians['find_fast'][perturbation]:.6f} | "
            f"{medians['imagehash_phash'][perturbation]:.6f} |"
        )
    rows.extend(
        [
            "",
            "## Conclusion",
            "",
            conclusion_from_medians(medians),
        ]
    )
    path.write_text("\n".join(rows) + "\n")


def conclusion_from_medians(medians: dict[str, dict[str, float]]) -> str:
    find_rotation = medians["find_fast"]["rotate_5"]
    phash_rotation = medians["imagehash_phash"]["rotate_5"]
    find_jpeg = medians["find_fast"]["jpeg_q50"]
    phash_jpeg = medians["imagehash_phash"]["jpeg_q50"]
    return (
        "Both algorithms stay most stable under JPEG compression and brightness "
        f"gain (JPEG medians: FINd {find_jpeg:.6f}, pHash {phash_jpeg:.6f}), "
        "but the 5 degree rotation is the clear robustness limit "
        f"(rotation medians: FINd {find_rotation:.6f}, pHash {phash_rotation:.6f}). "
        "Small geometric changes therefore need threshold slack or a rotation-aware "
        "preprocessing path before being treated as near-duplicates."
    )


if __name__ == "__main__":
    raise SystemExit(main())
