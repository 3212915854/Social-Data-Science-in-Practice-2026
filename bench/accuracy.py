"""Accuracy benchmark against imagehash pHash.

The public default reproduces the canonical replacement-free report-tier
result: 2,070 pairs from ``bench/results/pair_manifest_v2.csv``, with 1,035
positive and 1,035 negative pairs. The manifest can still be regenerated for
new datasets, but an existing manifest remains frozen unless
``--regenerate-manifest`` is passed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from bench.harness import (
    RESULTS_DIR,
    SEED,
    BenchmarkBlocker,
    platform_metadata,
    tier_image_paths,
    utc_timestamp,
    write_blocker,
    write_json,
)

MANIFEST_HEADER = [
    "pair_id",
    "path_a",
    "path_b",
    "family_a",
    "family_b",
    "label",
    "tier",
    "seed",
    "duplicate_policy",
]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the canonical FINd-vs-pHash accuracy benchmark."
    )
    parser.add_argument("--tier", choices=["report"], default="report")
    parser.add_argument("--pairs", type=int, default=2070)
    parser.add_argument("--positive-pairs", type=int, default=1035)
    parser.add_argument("--negative-pairs", type=int, default=1035)
    parser.add_argument("--bootstraps", type=int, default=200)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=RESULTS_DIR / "pair_manifest_v2.csv",
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR / "accuracy_v2")
    parser.add_argument("--regenerate-manifest", action="store_true")
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Create or validate the frozen pair manifest without hashing images.",
    )
    args = parser.parse_args()

    try:
        payload = run_accuracy(
            tier=args.tier,
            total_pairs=args.pairs,
            positive_pairs=args.positive_pairs,
            negative_pairs=args.negative_pairs,
            bootstraps=args.bootstraps,
            manifest_path=args.manifest,
            results_dir=args.results_dir,
            regenerate_manifest=args.regenerate_manifest,
            manifest_only=args.manifest_only,
        )
    except BenchmarkBlocker as exc:
        path = write_blocker("accuracy", str(exc))
        print(f"blocked: {path}")
        return 2

    if args.manifest_only:
        print(
            "manifest "
            f"pairs={payload['pair_count']} "
            f"positive={payload['positive_pair_count']} "
            f"negative={payload['negative_pair_count']} "
            f"path={payload['manifest']['path']}"
        )
        return 0

    find_best = payload["algorithms"]["find_fast"]["best_f1"]
    phash_best = payload["algorithms"]["imagehash_phash"]["best_f1"]
    print(
        "accuracy "
        f"pairs={payload['pair_count']} "
        f"find_auc={payload['algorithms']['find_fast']['auc']:.6f} "
        f"find_best_f1={find_best['f1']:.6f} "
        f"phash_auc={payload['algorithms']['imagehash_phash']['auc']:.6f} "
        f"phash_best_f1={phash_best['f1']:.6f}"
    )
    return 0


def run_accuracy(
    *,
    tier: str,
    total_pairs: int,
    positive_pairs: int,
    negative_pairs: int,
    bootstraps: int,
    manifest_path: Path,
    results_dir: Path,
    regenerate_manifest: bool,
    manifest_only: bool = False,
) -> dict[str, Any]:
    """Evaluate FINd-fast and pHash on a frozen pair manifest."""
    if total_pairs != positive_pairs + negative_pairs:
        raise BenchmarkBlocker("total pairs must equal positive plus negative pairs")

    if manifest_path.exists() and not regenerate_manifest:
        pairs = read_manifest(manifest_path)
    else:
        pairs = generate_manifest_rows(
            tier=tier,
            positive_pairs=positive_pairs,
            negative_pairs=negative_pairs,
            manifest_path=manifest_path,
        )

    validate_manifest(pairs, tier=tier, seed=SEED)
    if len(pairs) != total_pairs:
        raise BenchmarkBlocker(
            f"manifest has {len(pairs)} pairs, expected {total_pairs}"
        )
    positive_count = sum(1 for row in pairs if row["label"] == "1")
    negative_count = len(pairs) - positive_count
    if positive_count != positive_pairs or negative_count != negative_pairs:
        raise BenchmarkBlocker(
            "manifest label counts do not match requested positive/negative counts"
        )
    if manifest_only:
        return {
            "tier": tier,
            "seed": SEED,
            "pair_count": len(pairs),
            "positive_pair_count": positive_count,
            "negative_pair_count": negative_count,
            "manifest": {
                "path": str(manifest_path),
                "sha256": sha256_file(manifest_path),
                "duplicate_policy": pairs[0]["duplicate_policy"] if pairs else "",
            },
            "timestamp": utc_timestamp(),
        }

    try:
        from findb.fast import hash_image as find_hash
    except ImportError as exc:
        raise BenchmarkBlocker(
            "findb.fast is not importable; optimized FINd is required"
        ) from exc
    try:
        import imagehash
        from PIL import Image
    except ImportError as exc:
        raise BenchmarkBlocker("imagehash and Pillow are required for pHash") from exc

    paths = sorted(
        {Path(row["path_a"]) for row in pairs}
        | {Path(row["path_b"]) for row in pairs}
    )

    find_hashes = {path: find_hash(str(path)) for path in paths}
    phash_values = {}
    for path in paths:
        with Image.open(path) as image:
            phash_values[path] = imagehash.phash(image)

    labels = np.array([1 if row["label"] == "1" else 0 for row in pairs], dtype=np.int8)
    find_distances = np.array(
        [
            hamming_hex(
                find_hashes[Path(row["path_a"])],
                find_hashes[Path(row["path_b"])],
            )
            for row in pairs
        ],
        dtype=np.int16,
    )
    phash_distances = np.array(
        [
            phash_values[Path(row["path_a"])] - phash_values[Path(row["path_b"])]
            for row in pairs
        ],
        dtype=np.int16,
    )

    phash_bit_length = int(next(iter(phash_values.values())).hash.size)
    find_eval = evaluate_algorithm(
        distances=find_distances,
        labels=labels,
        bit_length=256,
        bootstraps=bootstraps,
        seed=SEED,
    )
    phash_eval = evaluate_algorithm(
        distances=phash_distances,
        labels=labels,
        bit_length=phash_bit_length,
        bootstraps=bootstraps,
        seed=SEED,
    )

    results_dir.mkdir(parents=True, exist_ok=True)
    manifest_sha = sha256_file(manifest_path)
    payload: dict[str, Any] = {
        "tier": tier,
        "seed": SEED,
        "pair_count": len(pairs),
        "positive_pair_count": int(labels.sum()),
        "negative_pair_count": int(len(labels) - labels.sum()),
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_sha,
            "duplicate_policy": pairs[0]["duplicate_policy"] if pairs else "",
        },
        "algorithms": {
            "find_fast": {
                "hash_bits": 256,
                "distance": "Hamming",
                **find_eval,
            },
            "imagehash_phash": {
                "hash_bits": phash_bit_length,
                "distance": "Hamming",
                "library": "imagehash.phash",
                **phash_eval,
            },
        },
        "timestamp": utc_timestamp(),
        **platform_metadata(),
    }
    write_json(results_dir / "accuracy.json", payload)
    write_roc_plot(payload, results_dir / "accuracy_roc.png")
    return payload


def generate_manifest_rows(
    *,
    tier: str,
    positive_pairs: int,
    negative_pairs: int,
    manifest_path: Path,
) -> list[dict[str, str]]:
    """Generate deterministic same-family and different-family image pairs.

    Positive labels come from shared filename prefixes. If a new dataset has
    fewer unique positive pairs than requested, positives are sampled with
    replacement and the manifest records that policy explicitly.
    """
    paths = tier_image_paths(tier)
    by_family: dict[str, list[Path]] = defaultdict(list)
    for path in paths:
        by_family[family_id(path)].append(path)

    unique_positives = []
    for family, family_paths in sorted(by_family.items()):
        ordered = sorted(family_paths)
        for left_index, left in enumerate(ordered):
            for right in ordered[left_index + 1 :]:
                unique_positives.append((left, right, family, family))
    if not unique_positives:
        raise BenchmarkBlocker("no positive pairs are available")
    available_negative_pairs = _available_negative_pair_count(by_family)
    if available_negative_pairs < negative_pairs:
        raise BenchmarkBlocker(
            "not enough unique cross-family pairs are available: "
            f"requested {negative_pairs}, found {available_negative_pairs}"
        )

    rng = random.Random(SEED)
    positive_policy = (
        "positive_with_replacement;negative_without_replacement"
        if len(unique_positives) < positive_pairs
        else "positive_without_replacement;negative_without_replacement"
    )
    if len(unique_positives) < positive_pairs:
        positives = [rng.choice(unique_positives) for _ in range(positive_pairs)]
    else:
        positives = rng.sample(unique_positives, positive_pairs)

    negatives = []
    seen_negative_keys: set[tuple[str, str]] = set()
    max_attempts = max(10_000, negative_pairs * 100)
    attempts = 0
    while len(negatives) < negative_pairs and attempts < max_attempts:
        attempts += 1
        left, right = rng.sample(paths, 2)
        left_family = family_id(left)
        right_family = family_id(right)
        if left_family == right_family:
            continue
        key = tuple(sorted((str(left), str(right))))
        if key in seen_negative_keys:
            continue
        seen_negative_keys.add(key)
        negatives.append((left, right, left_family, right_family))
    if len(negatives) < negative_pairs:
        negatives.extend(
            _deterministic_negative_pairs(
                by_family=by_family,
                needed=negative_pairs - len(negatives),
                seen_keys=seen_negative_keys,
            )
        )

    rows = []
    for left, right, left_family, right_family in positives:
        rows.append(
            _manifest_row(
                pair_id=len(rows),
                left=left,
                right=right,
                left_family=left_family,
                right_family=right_family,
                label=1,
                tier=tier,
                duplicate_policy=positive_policy,
            )
        )
    for left, right, left_family, right_family in negatives:
        rows.append(
            _manifest_row(
                pair_id=len(rows),
                left=left,
                right=right,
                left_family=left_family,
                right_family=right_family,
                label=0,
                tier=tier,
                duplicate_policy=positive_policy,
            )
        )
    rng.shuffle(rows)
    for pair_id, row in enumerate(rows):
        row["pair_id"] = str(pair_id)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_HEADER)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _available_negative_pair_count(by_family: dict[str, list[Path]]) -> int:
    """Count unordered cross-family pairs without materializing all of them."""
    total = sum(len(paths) for paths in by_family.values())
    same_family = sum(
        len(paths) * (len(paths) - 1) // 2 for paths in by_family.values()
    )
    return total * (total - 1) // 2 - same_family


def _deterministic_negative_pairs(
    *,
    by_family: dict[str, list[Path]],
    needed: int,
    seen_keys: set[tuple[str, str]],
) -> list[tuple[Path, Path, str, str]]:
    """Fill rare rejection-sampling shortfalls without risking an endless loop."""
    pairs = []
    families = [(family, sorted(paths)) for family, paths in sorted(by_family.items())]
    for left_index, (left_family, left_paths) in enumerate(families):
        for right_family, right_paths in families[left_index + 1 :]:
            for left in left_paths:
                for right in right_paths:
                    key = tuple(sorted((str(left), str(right))))
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    pairs.append((left, right, left_family, right_family))
                    if len(pairs) == needed:
                        return pairs
    raise BenchmarkBlocker("could not construct the requested negative pairs")


def _manifest_row(
    *,
    pair_id: int,
    left: Path,
    right: Path,
    left_family: str,
    right_family: str,
    label: int,
    tier: str,
    duplicate_policy: str,
) -> dict[str, str]:
    return {
        "pair_id": str(pair_id),
        "path_a": str(left),
        "path_b": str(right),
        "family_a": left_family,
        "family_b": right_family,
        "label": str(label),
        "tier": tier,
        "seed": str(SEED),
        "duplicate_policy": duplicate_policy,
    }


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(MANIFEST_HEADER) - set(reader.fieldnames or [])
        if missing:
            raise BenchmarkBlocker(f"manifest is missing columns: {sorted(missing)}")
        return list(reader)


def validate_manifest(rows: list[dict[str, str]], *, tier: str, seed: int) -> None:
    if not rows:
        raise BenchmarkBlocker("pair manifest is empty")
    for row in rows:
        if row["tier"] != tier:
            raise BenchmarkBlocker(
                f"manifest tier {row['tier']} does not match requested tier {tier}"
            )
        if row["seed"] != str(seed):
            raise BenchmarkBlocker(
                f"manifest seed {row['seed']} does not match required seed {seed}"
            )
        for key in ("path_a", "path_b"):
            if not Path(row[key]).exists():
                raise BenchmarkBlocker(f"manifest path is missing: {row[key]}")
        same_family = row["family_a"] == row["family_b"]
        if row["label"] not in {"0", "1"}:
            raise BenchmarkBlocker(f"invalid manifest label: {row['label']}")
        if row["label"] == "1" and not same_family:
            raise BenchmarkBlocker("positive manifest row has different families")
        if row["label"] == "0" and same_family:
            raise BenchmarkBlocker("negative manifest row has same families")


def evaluate_algorithm(
    *,
    distances: np.ndarray,
    labels: np.ndarray,
    bit_length: int,
    bootstraps: int,
    seed: int,
) -> dict[str, Any]:
    """Compute threshold metrics, AUC, best F1, and bootstrap intervals."""
    metrics = threshold_metrics(distances, labels, bit_length)
    auc = roc_auc(metrics)
    best = best_f1(metrics)
    bootstrap = bootstrap_ci(
        distances=distances,
        labels=labels,
        bit_length=bit_length,
        bootstraps=bootstraps,
        seed=seed,
    )
    return {
        "thresholds": metrics,
        "auc": auc,
        "best_f1": best,
        "bootstrap": bootstrap,
    }


def threshold_metrics(
    distances: np.ndarray,
    labels: np.ndarray,
    bit_length: int,
) -> list[dict[str, Any]]:
    """Sweep every Hamming threshold for one fixed hash bit length."""
    positive_hist = np.bincount(
        distances[labels == 1], minlength=bit_length + 1
    )[: bit_length + 1]
    negative_hist = np.bincount(
        distances[labels == 0], minlength=bit_length + 1
    )[: bit_length + 1]
    tp_values = np.cumsum(positive_hist)
    fp_values = np.cumsum(negative_hist)
    total_pos = int(positive_hist.sum())
    total_neg = int(negative_hist.sum())
    rows = []
    for threshold in range(bit_length + 1):
        tp = int(tp_values[threshold])
        fp = int(fp_values[threshold])
        fn = total_pos - tp
        tn = total_neg - fp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        rows.append(
            {
                "threshold": threshold,
                "normalized_threshold": threshold / bit_length,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "true_positive_rate": recall,
                "false_positive_rate": fp / total_neg if total_neg else 0.0,
            }
        )
    return rows


def best_f1(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Return the F1-best threshold, preferring smaller thresholds on ties."""
    best = max(metrics, key=lambda row: (row["f1"], -row["threshold"]))
    return {
        "threshold": best["threshold"],
        "normalized_threshold": best["normalized_threshold"],
        "f1": best["f1"],
        "precision": best["precision"],
        "recall": best["recall"],
        "confusion_matrix": {
            "tp": best["tp"],
            "fp": best["fp"],
            "tn": best["tn"],
            "fn": best["fn"],
        },
        "tie_rule": "smallest threshold when F1 ties",
    }


def roc_auc(metrics: list[dict[str, Any]]) -> float:
    """Integrate the ROC curve with the trapezoid rule."""
    points = [(0.0, 0.0)]
    points.extend(
        (row["false_positive_rate"], row["true_positive_rate"]) for row in metrics
    )
    points.append((1.0, 1.0))
    points = sorted(set(points))
    area = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        area += (x1 - x0) * (y0 + y1) / 2
    return float(area)


def bootstrap_ci(
    *,
    distances: np.ndarray,
    labels: np.ndarray,
    bit_length: int,
    bootstraps: int,
    seed: int,
) -> dict[str, Any]:
    if bootstraps <= 0:
        return {"iterations": 0}
    rng = np.random.default_rng(seed)
    aucs = []
    f1s = []
    count = len(labels)
    for _ in range(bootstraps):
        indices = rng.integers(0, count, size=count)
        metrics = threshold_metrics(distances[indices], labels[indices], bit_length)
        aucs.append(roc_auc(metrics))
        f1s.append(best_f1(metrics)["f1"])
    return {
        "iterations": bootstraps,
        "auc_95_ci": percentile_ci(aucs),
        "best_f1_95_ci": percentile_ci(f1s),
    }


def percentile_ci(values: list[float]) -> dict[str, float]:
    lower, upper = np.percentile(np.array(values), [2.5, 97.5])
    return {"lower": float(lower), "upper": float(upper)}


def write_roc_plot(payload: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    for key, label in [
        ("find_fast", "FINd fast"),
        ("imagehash_phash", "imagehash pHash"),
    ]:
        metrics = payload["algorithms"][key]["thresholds"]
        ax.plot(
            [row["false_positive_rate"] for row in metrics],
            [row["true_positive_rate"] for row in metrics],
            marker=".",
            markersize=2,
            linewidth=1,
            label=label,
        )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Accuracy ROC ({payload['tier']})")
    ax.legend()
    ax.grid(True, linestyle=":", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def hamming_hex(left: str, right: str) -> int:
    """Count bit differences between two same-length hexadecimal FINd hashes."""
    if len(left) != len(right):
        raise BenchmarkBlocker("FINd hash lengths differ")
    return sum(
        (int(left_digit, 16) ^ int(right_digit, 16)).bit_count()
        for left_digit, right_digit in zip(left, right, strict=True)
    )


def family_id(path: Path) -> str:
    """Extract the four-digit family label from ``XXXX_YYYYYYYY.jpg`` names."""
    return path.name.split("_", 1)[0]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
