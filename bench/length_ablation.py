"""FINd hash-length ablation on the frozen v2 pair manifest.

Assumptions: FINd hashes are computed once at 256 bits and truncated by hex
prefix for the ablation; pHash metrics are reused from the canonical v2 accuracy
artifact when its manifest fingerprint matches.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import numpy as np

from bench.accuracy import (
    evaluate_algorithm,
    hamming_hex,
    read_manifest,
    sha256_file,
    validate_manifest,
)
from bench.harness import (
    RESULTS_DIR,
    SEED,
    BenchmarkBlocker,
    platform_metadata,
    utc_timestamp,
    write_blocker,
    write_json,
)

FIND_BIT_LENGTHS = (64, 128, 256)
DEFAULT_MANIFEST = RESULTS_DIR / "pair_manifest_v2.csv"
DEFAULT_ACCURACY = RESULTS_DIR / "accuracy_v2" / "accuracy.json"
DEFAULT_OUTPUT_DIR = RESULTS_DIR / "length_ablation"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run FINd hash-length ablation.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--accuracy", type=Path, default=DEFAULT_ACCURACY)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstraps", type=int, default=200)
    args = parser.parse_args()

    try:
        payload = run_length_ablation(
            manifest_path=args.manifest,
            accuracy_path=args.accuracy,
            results_dir=args.results_dir,
            bootstraps=args.bootstraps,
        )
    except BenchmarkBlocker as exc:
        path = write_blocker("length_ablation", str(exc))
        print(f"blocked: {path}")
        return 2

    find_64 = payload["find_bit_lengths"]["64"]["best_f1"]["f1"]
    find_256 = payload["find_bit_lengths"]["256"]["best_f1"]["f1"]
    phash = payload["imagehash_phash_64"]["best_f1"]["f1"]
    print(
        "length_ablation "
        f"pairs={payload['pair_count']} "
        f"find64_best_f1={find_64:.6f} "
        f"find256_best_f1={find_256:.6f} "
        f"phash64_best_f1={phash:.6f}"
    )
    return 0


def run_length_ablation(
    *,
    manifest_path: Path,
    accuracy_path: Path,
    results_dir: Path,
    bootstraps: int,
) -> dict[str, Any]:
    pairs = read_manifest(manifest_path)
    validate_manifest(pairs, tier="report", seed=SEED)
    labels = np.array([1 if row["label"] == "1" else 0 for row in pairs], dtype=np.int8)

    try:
        from findb.fast import hash_image as find_hash
    except ImportError as exc:
        raise BenchmarkBlocker(
            "findb.fast is not importable; optimized FINd is required"
        ) from exc

    paths = sorted(
        {Path(row["path_a"]) for row in pairs}
        | {Path(row["path_b"]) for row in pairs}
    )
    find_hashes = {path: find_hash(str(path)) for path in paths}
    _validate_find_hashes(find_hashes)

    find_results: dict[str, Any] = {}
    for bit_length in FIND_BIT_LENGTHS:
        hex_chars = bit_length // 4
        distances = np.array(
            [
                hamming_hex(
                    find_hashes[Path(row["path_a"])][:hex_chars],
                    find_hashes[Path(row["path_b"])][:hex_chars],
                )
                for row in pairs
            ],
            dtype=np.int16,
        )
        find_results[str(bit_length)] = {
            "algorithm": "find_fast",
            "hash_bits": bit_length,
            "source_hash_bits": 256,
            "truncation": "hex_prefix",
            "prefix_hex_chars": hex_chars,
            "distance": "Hamming",
            "storage_bytes_per_hash": bit_length // 8,
            "distance_bit_comparisons_per_pair": bit_length,
            "relative_storage_vs_find_64": bit_length / 64,
            **evaluate_algorithm(
                distances=distances,
                labels=labels,
                bit_length=bit_length,
                bootstraps=bootstraps,
                seed=SEED,
            ),
        }

    manifest_sha = sha256_file(manifest_path)
    phash_reference = load_phash_reference(
        accuracy_path=accuracy_path,
        manifest_sha=manifest_sha,
        pair_count=len(pairs),
    )
    payload: dict[str, Any] = {
        "analysis": "FINd hash-length ablation on the canonical v2 manifest",
        "tier": "report",
        "seed": SEED,
        "pair_count": len(pairs),
        "positive_pair_count": int(labels.sum()),
        "negative_pair_count": int(len(labels) - labels.sum()),
        "manifest": {
            "path": str(manifest_path),
            "sha256": manifest_sha,
            "duplicate_policy": pairs[0]["duplicate_policy"] if pairs else "",
        },
        "find_bit_lengths": find_results,
        "imagehash_phash_64": phash_reference,
        "cost_model": {
            "scope": "post-hash storage and Hamming comparison width",
            "find_hashing_cpu_note": (
                "FINd was still computed as a 256-bit hash before prefix "
                "truncation, so this ablation does not claim image hashing CPU "
                "savings for shorter prefixes."
            ),
            "find_storage_bytes_per_hash": {
                str(bits): bits // 8 for bits in FIND_BIT_LENGTHS
            },
            "imagehash_phash_storage_bytes_per_hash": 8,
        },
        "timestamp": utc_timestamp(),
        **platform_metadata(),
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    write_json(results_dir / "length_ablation.json", payload)
    write_length_plot(payload, results_dir / "length_ablation.png")
    write_summary(payload, results_dir / "length_ablation.md")
    return payload


def _validate_find_hashes(find_hashes: dict[Path, str]) -> None:
    for path, value in find_hashes.items():
        if len(value) != 64:
            raise BenchmarkBlocker(
                f"FINd hash for {path} is {len(value)} hex chars, expected 64"
            )
        try:
            int(value, 16)
        except ValueError as exc:
            raise BenchmarkBlocker(f"FINd hash for {path} is not hex") from exc


def load_phash_reference(
    *,
    accuracy_path: Path,
    manifest_sha: str,
    pair_count: int,
) -> dict[str, Any]:
    if not accuracy_path.exists():
        raise BenchmarkBlocker(f"pHash reference is missing: {accuracy_path}")

    import json

    accuracy = json.loads(accuracy_path.read_text())
    if accuracy.get("pair_count") != pair_count:
        raise BenchmarkBlocker(
            "pHash reference pair count does not match the ablation manifest"
        )
    if accuracy.get("manifest", {}).get("sha256") != manifest_sha:
        raise BenchmarkBlocker(
            "pHash reference manifest sha256 does not match the ablation manifest"
        )
    try:
        phash = copy.deepcopy(accuracy["algorithms"]["imagehash_phash"])
    except KeyError as exc:
        raise BenchmarkBlocker("pHash reference is missing from accuracy_v2") from exc
    if phash.get("hash_bits") != 64:
        raise BenchmarkBlocker("pHash reference is not 64 bits")

    phash.update(
        {
            "algorithm": "imagehash_phash",
            "source": str(accuracy_path),
            "storage_bytes_per_hash": 8,
            "distance_bit_comparisons_per_pair": 64,
            "reference_reused": True,
        }
    )
    return phash


def write_length_plot(payload: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bit_lengths = sorted(int(bits) for bits in payload["find_bit_lengths"])
    phash = payload["imagehash_phash_64"]
    series = [
        (
            "auc",
            "AUC",
            [payload["find_bit_lengths"][str(bits)]["auc"] for bits in bit_lengths],
            phash["auc"],
        ),
        (
            "best_f1",
            "Best F1",
            [
                payload["find_bit_lengths"][str(bits)]["best_f1"]["f1"]
                for bits in bit_lengths
            ],
            phash["best_f1"]["f1"],
        ),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharex=True)
    for ax, (_, ylabel, find_values, phash_value) in zip(axes, series, strict=True):
        ax.plot(
            bit_lengths,
            find_values,
            marker="o",
            linewidth=1.8,
            label="FINd prefix",
        )
        ax.scatter([64], [phash_value], marker="s", s=45, label="pHash 64")
        lower = min(find_values + [phash_value])
        ax.set_ylim(max(0.0, lower - 0.01), 1.001)
        ax.set_xticks(bit_lengths)
        ax.set_xlabel("Hash bits")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle=":", linewidth=0.6)
    axes[0].legend(loc="lower right")
    fig.suptitle("FINd hash-length ablation on v2 manifest")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_summary(payload: dict[str, Any], path: Path) -> None:
    rows = []
    for bits in sorted(int(bits) for bits in payload["find_bit_lengths"]):
        rows.append((f"FINd prefix {bits}", payload["find_bit_lengths"][str(bits)]))
    rows.append(("imagehash pHash 64", payload["imagehash_phash_64"]))

    find_64 = payload["find_bit_lengths"]["64"]
    find_256 = payload["find_bit_lengths"]["256"]
    phash = payload["imagehash_phash_64"]
    auc_delta = find_256["auc"] - find_64["auc"]
    f1_delta = find_256["best_f1"]["f1"] - find_64["best_f1"]["f1"]
    phash_auc_delta = phash["auc"] - find_64["auc"]
    find_f1_delta = find_64["best_f1"]["f1"] - phash["best_f1"]["f1"]
    auc_overlap = _intervals_overlap(
        find_64["bootstrap"]["auc_95_ci"],
        find_256["bootstrap"]["auc_95_ci"],
    )
    f1_overlap = _intervals_overlap(
        find_64["bootstrap"]["best_f1_95_ci"],
        find_256["bootstrap"]["best_f1_95_ci"],
    )

    lines = [
        "# FINd Hash-Length Ablation",
        "",
        "Generated by `bench/length_ablation.py` on the canonical v2 manifest.",
        "",
        f"- Manifest: `{payload['manifest']['path']}`",
        f"- Pair count: {payload['pair_count']} "
        f"({payload['positive_pair_count']} positive, "
        f"{payload['negative_pair_count']} negative)",
        "- FINd truncation: hex prefix, so 64 bits = first 16 hex chars, "
        "128 bits = first 32, 256 bits = full 64.",
        "- pHash reference: reused from "
        f"`{payload['imagehash_phash_64']['source']}`.",
        "",
        "| Algorithm | Bits | Bytes/hash | AUC | AUC 95% CI | Best F1 | "
        "Best F1 95% CI | Threshold | TP | FP | TN | FN |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, result in rows:
        bits = result["hash_bits"]
        best = result["best_f1"]
        matrix = best["confusion_matrix"]
        lines.append(
            f"| {label} | {bits} | {result['storage_bytes_per_hash']} | "
            f"{result['auc']:.6f} | {_ci_text(result['bootstrap']['auc_95_ci'])} | "
            f"{best['f1']:.6f} | "
            f"{_ci_text(result['bootstrap']['best_f1_95_ci'])} | "
            f"{best['threshold']} | {matrix['tp']} | {matrix['fp']} | "
            f"{matrix['tn']} | {matrix['fn']} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            f"Moving FINd from 64 to 256 bits changes AUC by {auc_delta:+.6f} "
            f"and best F1 by {f1_delta:+.6f}, while storage and Hamming "
            "comparison width increase from 8 bytes to 32 bytes per hash. "
            f"The 64-bit and 256-bit bootstrap intervals "
            f"{'overlap' if auc_overlap else 'do not overlap'} for AUC and "
            f"{'overlap' if f1_overlap else 'do not overlap'} for best F1.",
            "",
            f"Against the chosen 64-bit `imagehash.phash` reference, FINd-64 is "
            f"{-phash_auc_delta:+.6f} AUC relative to pHash and "
            f"{find_f1_delta:+.6f} best F1 relative to pHash on the same v2 "
            "pairs. The pHash row is reused from the v2 accuracy run rather "
            "than rehashed.",
            "",
            "This should be read as a perceptual-hash trade-off, not as a "
            "semantic duplicate detector. Training-free perceptual hashes are "
            "designed to keep common low-level perturbations of the same image "
            "nearby in Hamming space; they are not expected to identify two "
            "different images that express the same meme or concept. Longer "
            "hashes can improve discriminability by reducing collisions, but "
            "they also increase storage and comparison cost. Learned embeddings "
            "sit in a different part of the design space: they may capture more "
            "semantic similarity, but require model inference and usually a "
            "larger index representation.",
            "",
            "Cost caveat: this ablation truncates the optimized FINd output after "
            "the 256-bit hash has been computed. It measures storage and "
            "Hamming-comparison width, not image decoding or FINd CPU savings "
            "from a hypothetical native shorter-hash implementation.",
            "",
            "Artifacts:",
            "",
            "- `bench/results/length_ablation/length_ablation.json`",
            "- `bench/results/length_ablation/length_ablation.png`",
        ]
    )
    path.write_text("\n".join(lines) + "\n")


def _ci_text(ci: dict[str, float]) -> str:
    return f"{ci['lower']:.6f}-{ci['upper']:.6f}"


def _intervals_overlap(left: dict[str, float], right: dict[str, float]) -> bool:
    return left["lower"] <= right["upper"] and right["lower"] <= left["upper"]


if __name__ == "__main__":
    raise SystemExit(main())
