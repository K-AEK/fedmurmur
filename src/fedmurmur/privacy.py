"""Differential privacy: noise for releases, and an accountant for the running total.

The accountant tracks Rényi differential privacy of the Poisson-subsampled
Gaussian mechanism (Mironov et al., 2019), at whole orders, and converts it to
(epsilon, delta) with the bound of Canonne et al. (2020).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .errors import BudgetExhausted
from .tree import Vector

_ORDERS = (*range(2, 64), 80, 96, 128, 192, 256, 512, 1024)


@dataclass(frozen=True)
class Gaussian:
    """Clip each agent's contribution to `clip` and add noise of `noise * clip`."""

    noise: float
    clip: float

    def __post_init__(self) -> None:
        if not (self.noise > 0 and self.clip > 0):
            raise ValueError("noise and clip must be positive")


@dataclass(frozen=True)
class Budget:
    epsilon: float
    delta: float = 1e-5

    def __post_init__(self) -> None:
        if not (self.epsilon > 0 and 0 < self.delta < 1):
            raise ValueError("epsilon must be positive and delta between 0 and 1")


class Accountant:
    """Adds up the privacy cost of every noisy release."""

    def __init__(self, budget: Budget) -> None:
        self.budget = budget
        self._spent = np.zeros(len(_ORDERS))

    @property
    def epsilon(self) -> float:
        """Privacy spent so far, at the budget's delta."""
        return self._epsilon(self._spent)

    def charge(self, noise: float, sampling_rate: float) -> None:
        """Record a release, or refuse it if it does not fit in the budget."""
        spent = self._spent + [gaussian_rdp(noise, sampling_rate, order) for order in _ORDERS]
        needed = self._epsilon(spent)
        if needed > self.budget.epsilon:
            raise BudgetExhausted(
                f"This release would raise epsilon to {needed:.2f}, "
                f"over the budget of {self.budget.epsilon:g}"
            )
        self._spent = spent

    def _epsilon(self, spent: Vector) -> float:
        if not spent.any():
            return 0.0
        orders = np.array(_ORDERS, dtype=np.float64)
        bounds = (
            spent
            + np.log1p(-1 / orders)
            - (math.log(self.budget.delta) + np.log(orders)) / (orders - 1)
        )
        return max(0.0, float(bounds.min()))


def gaussian_rdp(noise: float, sampling_rate: float, order: int) -> float:
    """Rényi divergence of one release, for agents sampled independently at `sampling_rate`."""
    if not 0 < sampling_rate <= 1:
        raise ValueError("sampling_rate must be in (0, 1]")
    if sampling_rate == 1:
        return order / (2 * noise**2)
    terms = [
        math.lgamma(order + 1)
        - math.lgamma(k + 1)
        - math.lgamma(order - k + 1)
        + k * math.log(sampling_rate)
        + (order - k) * math.log1p(-sampling_rate)
        + (k * k - k) / (2 * noise**2)
        for k in range(order + 1)
    ]
    return max(0.0, float(np.logaddexp.reduce(terms)) / (order - 1))


def clip_by_norm(vector: Vector, limit: float) -> Vector:
    """Shrink a vector to an L2 norm of at most `limit`."""
    norm = float(np.linalg.norm(vector))
    return vector * (limit / norm) if norm > limit else vector
