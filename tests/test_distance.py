"""Tests for FINd hash distance helpers."""

import pytest

from findb.distance import hamming_hex


def test_identical_hashes_have_zero_distance():
    """Identical hashes must compare as zero so API same-image checks are stable."""
    assert hamming_hex("0f", "0f") == 0


def test_fully_different_hashes_count_every_bit():
    """A max-distance case catches nibble ordering mistakes in hex bit counting."""
    assert hamming_hex("00", "ff") == 8


def test_one_bit_difference_is_counted_once():
    """A one-bit case protects against accidentally counting hex digits, not bits."""
    assert hamming_hex("00", "01") == 1


def test_length_mismatch_raises_value_error():
    """Unequal hash lengths are incomparable and should fail before serving JSON."""
    with pytest.raises(ValueError, match="equal length"):
        hamming_hex("0", "00")
