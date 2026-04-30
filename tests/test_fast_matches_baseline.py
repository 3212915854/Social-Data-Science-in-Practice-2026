"""Fast FINd correctness checks against the reference implementation."""

import numpy as np
import pytest
from PIL import Image

from findb.baseline import FINDHasher
from findb.baseline import hash_image as baseline_hash_image
from findb.fast import FastFINDHasher
from findb.fast import hash_image as fast_hash_image


def test_fast_matches_baseline_on_synthetic_images(tmp_path):
    """Synthetic RGB and greyscale cases prove the optimized hash is bit-stable."""
    rng = np.random.default_rng(42)
    cases = [
        ("rgb_square.jpg", rng.integers(0, 256, size=(80, 80, 3), dtype=np.uint8)),
        (
            "rgb_landscape.jpg",
            rng.integers(0, 256, size=(96, 144, 3), dtype=np.uint8),
        ),
        ("gray_square.jpg", rng.integers(0, 256, size=(128, 128), dtype=np.uint8)),
    ]

    for name, pixels in cases:
        path = tmp_path / name
        Image.fromarray(pixels).save(path, format="JPEG")
        assert fast_hash_image(str(path)) == baseline_hash_image(str(path))


def test_fast_box_filter_matches_baseline_stride_quirk():
    """Directly pin the row-stride behaviour preserved by the optimization."""
    rng = np.random.default_rng(7)
    cases = [(4, 4), (3, 5), (5, 8)]

    for rows, cols in cases:
        input_ = rng.random(rows * cols).tolist()
        baseline_output = [-1.0] * (rows * cols)
        fast_output = [-1.0] * (rows * cols)

        FINDHasher.box_filter(input_, baseline_output, rows, cols, 4, 3)
        FastFINDHasher.box_filter(input_, fast_output, rows, cols, 4, 3)

        assert fast_output == baseline_output


def test_fast_box_filter_matches_baseline_portrait_failure():
    """Raw portrait buffers preserve the reference implementation's failure mode.

    This pins the low-level stride quirk directly. The public optimized image
    path normalizes portrait images before this filter stage, because the
    baseline's raw portrait buffer behaviour is an out-of-bounds bug rather
    than a meaningful hash contract.
    """
    rows, cols = 5, 3
    input_ = [float(value) for value in range(rows * cols)]
    baseline_output = [-1.0] * (rows * cols)
    fast_output = [-1.0] * (rows * cols)

    with pytest.raises(IndexError):
        FINDHasher.box_filter(input_, baseline_output, rows, cols, 4, 3)
    with pytest.raises(IndexError):
        FastFINDHasher.box_filter(input_, fast_output, rows, cols, 4, 3)

    assert fast_output == baseline_output

