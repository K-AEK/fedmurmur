"""Rules that merge updates while ignoring hostile ones.

They compare individual updates, so agents must allow `Reveal.EVERYTHING`.
Each rule maps a matrix with one row per agent to a single vector.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from .tree import Vector

type Rule = Callable[[NDArray[np.float64]], Vector]


def median(rows: NDArray[np.float64]) -> Vector:
    """Coordinate-wise median. Holds while fewer than half of the agents are hostile."""
    return np.asarray(np.median(rows, axis=0), dtype=np.float64)


def trimmed_mean(trim: float = 0.2) -> Rule:
    """Drop the `trim` highest and lowest share of each coordinate, then average."""
    if not 0 <= trim < 0.5:
        raise ValueError("trim must be in [0, 0.5)")

    def rule(rows: NDArray[np.float64]) -> Vector:
        cut = int(np.ceil(trim * len(rows)))
        if 2 * cut >= len(rows):
            raise ValueError("Too few agents to trim")
        ordered = np.sort(rows, axis=0)
        return np.asarray(ordered[cut : len(rows) - cut].mean(axis=0), dtype=np.float64)

    return rule


def krum(hostile: int, keep: int = 1) -> Rule:
    """Average the `keep` updates that sit closest to their neighbours (Blanchard et al., 2017)."""

    def rule(rows: NDArray[np.float64]) -> Vector:
        if len(rows) < 2 * hostile + 3 or keep > len(rows) - hostile:
            raise ValueError(f"Krum cannot tolerate {hostile} hostile agents out of {len(rows)}")
        norms = np.sum(rows**2, axis=1)
        distances = np.maximum(norms[:, None] + norms[None, :] - 2 * rows @ rows.T, 0)
        np.fill_diagonal(distances, np.inf)
        neighbours = len(rows) - hostile - 2
        scores = np.sort(distances, axis=1)[:, :neighbours].sum(axis=1)
        best = np.argsort(scores, kind="stable")[:keep]
        return np.asarray(rows[best].mean(axis=0), dtype=np.float64)

    return rule
