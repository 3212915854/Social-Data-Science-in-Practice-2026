"""Regression tests for benchmark-script guardrails."""

import json

import pytest

from bench import accuracy, scaling
from bench.harness import BenchmarkBlocker


def _touch(path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"placeholder")


def test_validate_manifest_rejects_unknown_labels(tmp_path):
    """Labels other than 0/1 must not silently become negatives."""
    left = tmp_path / "0001_left.jpg"
    right = tmp_path / "0001_right.jpg"
    _touch(left)
    _touch(right)

    row = {
        "pair_id": "0",
        "path_a": str(left),
        "path_b": str(right),
        "family_a": "0001",
        "family_b": "0001",
        "label": "2",
        "tier": "report",
        "seed": "42",
        "duplicate_policy": "test",
    }

    with pytest.raises(BenchmarkBlocker, match="invalid manifest label"):
        accuracy.validate_manifest([row], tier="report", seed=42)


def test_generate_manifest_blocks_when_negative_pairs_are_impossible(
    tmp_path, monkeypatch
):
    """One-family datasets cannot satisfy the negative-pair contract."""
    paths = [tmp_path / "0001_left.jpg", tmp_path / "0001_right.jpg"]
    for path in paths:
        _touch(path)
    monkeypatch.setattr(accuracy, "tier_image_paths", lambda _tier: paths)

    with pytest.raises(BenchmarkBlocker, match="not enough unique cross-family"):
        accuracy.generate_manifest_rows(
            tier="report",
            positive_pairs=1,
            negative_pairs=1,
            manifest_path=tmp_path / "pairs.csv",
        )


def test_scaling_blocks_when_tier_is_smaller_than_configured_samples(
    tmp_path, monkeypatch
):
    """Small custom tiers should fail clearly instead of writing empty results."""
    paths = [tmp_path / f"000{i}_image.jpg" for i in range(5)]
    monkeypatch.setattr(scaling, "tier_image_paths", lambda _tier: paths)

    with pytest.raises(BenchmarkBlocker, match="no configured sample sizes"):
        scaling.run_scaling(
            implementation="fast",
            tier="dev",
            warmup=0,
            reps=1,
            results_dir=tmp_path / "results",
        )


def test_cost_compare_reproduces_public_fast_vs_phash_shape(tmp_path):
    """The public cost table is generated from fast and pHash artifacts only."""
    _write_scaling_json(
        tmp_path,
        "fast",
        [
            {"n": 10, "median_s": 2.0, "iqr_s": 0.1, "peak_mb": 2.0},
            {"n": 20, "median_s": 4.0, "iqr_s": 0.2, "peak_mb": 2.5},
        ],
    )
    _write_scaling_json(
        tmp_path,
        "imagehash",
        [
            {"n": 10, "median_s": 0.5, "iqr_s": 0.02, "peak_mb": 0.1},
            {"n": 20, "median_s": 1.0, "iqr_s": 0.05, "peak_mb": 0.2},
        ],
        comparator="pHash",
    )

    path = scaling.write_cost_compare(tmp_path)

    assert path is not None
    text = path.read_text()
    assert "baseline median" not in text
    assert "pHash speed advantage" in text
    assert "| 20 | 4.000000 | 0.200000 | 1.000000 | 0.050000 | 4.00x |" in text
    assert "| FINd fast | report | 20 | 2.500000 |" in text


def _write_scaling_json(
    results_dir,
    implementation: str,
    measurements: list[dict[str, float]],
    *,
    comparator=None,
) -> None:
    payload = {
        "implementation": implementation,
        "comparator": comparator,
        "tier": "report",
        "tier_image_count": 20,
        "n_values": [row["n"] for row in measurements],
        "warmup": 1,
        "repetitions": 2,
        "seed": 42,
        "measurements": measurements,
    }
    (results_dir / f"{implementation}_scaling.json").write_text(
        json.dumps(payload, indent=2) + "\n"
    )
