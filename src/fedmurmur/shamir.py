"""Shamir secret sharing: split 32 bytes so that any `threshold` shares rebuild them.

Fewer shares reveal nothing at all, whatever computing power an attacker has.
"""

from __future__ import annotations

import secrets
from collections.abc import Mapping

PRIME = 2**256 + 297
"""The smallest prime above 2**256, so any 32-byte secret fits."""

_SECRET_SIZE = 32
_SHARE_SIZE = 33


def split(secret: bytes, count: int, threshold: int) -> dict[int, bytes]:
    """Return `count` shares, numbered from 1."""
    if len(secret) != _SECRET_SIZE:
        raise ValueError("The secret must be 32 bytes long")
    if not 1 <= threshold <= count:
        raise ValueError("The threshold must be between 1 and the number of shares")
    coefficients = [
        int.from_bytes(secret),
        *(secrets.randbelow(PRIME) for _ in range(threshold - 1)),
    ]

    def evaluate(x: int) -> int:
        result = 0
        for coefficient in reversed(coefficients):
            result = (result * x + coefficient) % PRIME
        return result

    return {x: evaluate(x).to_bytes(_SHARE_SIZE) for x in range(1, count + 1)}


def combine(shares: Mapping[int, bytes]) -> bytes:
    """Rebuild the secret. With too few or wrong shares, the result is meaningless."""
    total = 0
    for x, share in shares.items():
        numerator = denominator = 1
        for other in shares:
            if other != x:
                numerator = numerator * other % PRIME
                denominator = denominator * (other - x) % PRIME
        total += int.from_bytes(share) * numerator * pow(denominator, -1, PRIME)
    return (total % PRIME % 2**256).to_bytes(_SECRET_SIZE)
