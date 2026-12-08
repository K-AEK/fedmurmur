"""Federated training: local SGD, aggregation strategies and the training loop."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .agent import Context, LocalFunction
from .errors import BudgetExhausted, ProtocolAborted
from .federation import Cohort, Federation, Placed
from .models import LossAndGradient
from .privacy import Gaussian
from .robust import Rule
from .tree import Tree, add, subtract, tree_map


def local_sgd(
    loss: LossAndGradient,
    *,
    learning_rate: float = 0.1,
    epochs: int = 1,
    batch_size: int = 32,
    proximal: float = 0.0,
) -> LocalFunction:
    """Train on an agent's own `(x, y)` data.

    The result holds the weight change, the number of samples, the mean loss
    after training and the reliability score used by `DASA`. A positive
    `proximal` pulls agents back to the global model, which gives FedProx.
    """

    def train(agent: Context, weights: Tree) -> Tree:
        x, y = agent.data
        local = weights
        for _ in range(epochs):
            order = agent.rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                batch = order[start : start + batch_size]
                _, gradient = loss(local, x[batch], y[batch])
                if proximal:
                    gradient = add(gradient, subtract(local, weights), proximal)
                local = add(local, gradient, -learning_rate)
        losses, _ = loss(local, x, y)
        low, high = np.quantile(losses, [0.25, 0.75])
        return {
            "delta": subtract(local, weights),
            "samples": float(len(y)),
            "loss": float(losses.mean()),
            "reliability": max(0.0, 1 - float(high - low) / len(y)),
        }

    return train


class Strategy(Protocol):
    """Turns the agents' results into one change of the global model."""

    def combine(self, updates: Placed) -> Tree: ...


@dataclass(frozen=True)
class FedAvg:
    """Secure mean weighted by sample count (McMahan et al., 2017)."""

    def combine(self, updates: Placed) -> Tree:
        return updates["delta"].mean(weight=updates["samples"])


@dataclass(frozen=True)
class PrivateFedAvg:
    """Secure, clipped and noisy mean (McMahan et al., 2018). Protects whole agents."""

    privacy: Gaussian

    def combine(self, updates: Placed) -> Tree:
        return updates["delta"].mean(privacy=self.privacy)


@dataclass(frozen=True)
class DASA:
    """Data-based Adaptive Selective Aggregation.

    Keeps agents whose loss lies between the first and third quartiles, weighted
    by how stable their losses are. Agents reveal one number each, their loss
    (`Reveal.SCALARS`). Their updates stay hidden inside a secure sum.
    """

    def combine(self, updates: Placed) -> Tree:
        losses = {n: v for n, v in updates["loss"].reveal().items() if np.isfinite(v)}
        if not losses:
            raise ProtocolAborted("No agent reported a usable loss")
        low, high = np.quantile(list(losses.values()), [0.25, 0.75])
        trusted = updates.only(name for name, loss in losses.items() if low <= loss <= high)
        return trusted["delta"].mean(weight=trusted["reliability"])


@dataclass(frozen=True)
class Robust:
    """Merge updates with a rule from `fedmurmur.robust`. Needs `Reveal.EVERYTHING`."""

    rule: Rule

    def combine(self, updates: Placed) -> Tree:
        return updates["delta"].aggregate(self.rule)


@dataclass(frozen=True)
class Round:
    number: int
    sampled: int
    completed: bool
    """False when too many agents dropped out, which leaves the model unchanged."""
    metric: float | None
    epsilon: float | None


@dataclass(frozen=True)
class Result:
    weights: Tree
    history: list[Round]
    stopped_by_budget: bool


def fit(
    federation: Federation,
    weights: Tree,
    train: LocalFunction,
    *,
    strategy: Strategy | None = None,
    rounds: int = 10,
    select: Callable[[Federation], Cohort] | None = None,
    momentum: float = 0.0,
    evaluate: Callable[[Tree], float] | None = None,
) -> Result:
    """Train a global model.

    Args:
        train: Local function, usually from `local_sgd`.
        select: Picks the agents of each round. Everyone by default.
        momentum: Server momentum. Zero gives plain averaging.
        evaluate: Scores the global model after each round, on public data.
    """
    strategy = strategy or FedAvg()
    history: list[Round] = []
    velocity = None
    for number in range(1, rounds + 1):
        cohort = select(federation) if select else federation.sample(rate=1)
        updates = cohort.map(train, weights)
        completed = True
        try:
            change = strategy.combine(updates)
        except BudgetExhausted:
            return Result(weights, history, stopped_by_budget=True)
        except ProtocolAborted:
            completed = False
        else:
            velocity = change if velocity is None else add(change, velocity, momentum)
            weights = tree_map(np.add, weights, velocity)
        finally:
            updates.discard()
        history.append(
            Round(
                number,
                len(cohort),
                completed,
                evaluate(weights) if evaluate else None,
                federation.accountant.epsilon if federation.accountant else None,
            )
        )
    return Result(weights, history, stopped_by_budget=False)
