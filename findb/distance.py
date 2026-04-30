"""Hamming distance helpers for FINd hashes.

Assumptions: FINd hashes are hexadecimal strings with equal length when they
are comparable; invalid hex digits should naturally raise `ValueError`.
"""


def hamming_hex(a: str, b: str) -> int:
    """Count differing bits between two equal-length hexadecimal strings.

    Parameters are hexadecimal hash strings. The function raises
    ``ValueError`` when lengths differ or when either string contains invalid
    hexadecimal characters.
    """
    if len(a) != len(b):
        raise ValueError(
            f"hex strings must have equal length, got {len(a)} and {len(b)}"
        )
    return sum(
        (int(left, 16) ^ int(right, 16)).bit_count()
        for left, right in zip(a, b, strict=True)
    )
