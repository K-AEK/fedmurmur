"""Two small NumPy classifiers, enough to try ideas without a deep learning library.

Any other model works too: write a function that maps `(weights, x, y)` to the
loss of each sample and the gradient of their mean.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .tree import Tree

type Array = NDArray[Any]
type LossAndGradient = Callable[[Tree, Array, Array], tuple[Array, Tree]]


def init_mlp(sizes: list[int], rng: np.random.Generator) -> Tree:
    """Weights of a ReLU network, such as `[64, 32, 10]`. Two sizes give a linear model."""
    return [
        {"w": rng.normal(0, np.sqrt(2 / before), (before, after)), "b": np.zeros(after)}
        for before, after in itertools.pairwise(sizes)
    ]


def mlp_logits(weights: Tree, x: Array) -> Array:
    return _activations(weights, x)[-1]


def mlp_loss(weights: Tree, x: Array, y: Array) -> tuple[Array, Tree]:
    """Cross-entropy of each sample, and the gradient of the mean."""
    activations = _activations(weights, x)
    logits = activations[-1]
    log_p = logits - np.logaddexp.reduce(logits, axis=1, keepdims=True)
    rows = np.arange(len(y))
    signal = np.exp(log_p)
    signal[rows, y] -= 1
    signal /= len(y)
    gradient = []
    for layer, inputs in zip(reversed(weights), reversed(activations[:-1]), strict=True):
        gradient.append({"w": inputs.T @ signal, "b": signal.sum(axis=0)})
        signal = (signal @ layer["w"].T) * (inputs > 0)
    return -log_p[rows, y], gradient[::-1]


def accuracy(weights: Tree, x: Array, y: Array) -> float:
    return float(np.mean(mlp_logits(weights, x).argmax(axis=1) == y))


def _activations(weights: Tree, x: Array) -> list[Array]:
    result = [x]
    for index, layer in enumerate(weights):
        output = result[-1] @ layer["w"] + layer["b"]
        result.append(output if index == len(weights) - 1 else np.maximum(output, 0))
    return result
