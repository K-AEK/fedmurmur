import numpy as np
import pytest

from fedmurmur import (
    DASA,
    Budget,
    Faults,
    FedAvg,
    Federation,
    Gaussian,
    Policy,
    PrivateFedAvg,
    Reveal,
    Robust,
    fit,
    local_sgd,
    models,
    robust,
)
from fedmurmur.tree import ravel, shape_of, unravel

TRAIN = local_sgd(models.mlp_loss, learning_rate=0.2, epochs=2, batch_size=16)
CENTRES = np.random.default_rng(1).normal(0, 2, (4, 10))


def blobs(count, rng):
    y = rng.integers(4, size=count)
    return CENTRES[y] + rng.normal(0, 1, (count, 10)), y


def run(strategy, *, agents=12, rounds=8, hostile=0, **options):
    rng = np.random.default_rng(2)
    fed = Federation({f"a{i}": blobs(60, rng) for i in range(agents)}, seed=0, **options)
    for i in range(hostile):
        fed.agent(f"a{i}").attack = lambda _, update, seed=i: {
            **update,
            "delta": models.init_mlp([10, 4], np.random.default_rng(seed)),
            "loss": 50.0,
        }
    x, y = blobs(500, rng)
    start = models.init_mlp([10, 4], rng)
    score = lambda w: models.accuracy(w, x, y)  # noqa: E731
    return fit(fed, start, TRAIN, strategy=strategy, rounds=rounds, evaluate=score)


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    weights, (x, y) = models.init_mlp([10, 6, 4], rng), blobs(20, rng)
    _, gradient = models.mlp_loss(weights, x, y)
    flat, shape = ravel(weights), shape_of(weights)
    for i in rng.integers(flat.size, size=20):
        step = np.zeros_like(flat)
        step[i] = 1e-6
        up, _ = models.mlp_loss(unravel(flat + step, shape), x, y)
        down, _ = models.mlp_loss(unravel(flat - step, shape), x, y)
        assert (up.mean() - down.mean()) / 2e-6 == pytest.approx(ravel(gradient)[i], abs=1e-5)


def test_fedavg_learns_despite_dropouts():
    result = run(FedAvg(), faults=Faults(dropout=0.1))
    assert result.history[-1].metric > 0.95


@pytest.mark.parametrize(
    ("strategy", "reveal"),
    [(DASA(), Reveal.SCALARS), (Robust(robust.median), Reveal.EVERYTHING)],
)
def test_defences_survive_hostile_agents(strategy, reveal):
    result = run(strategy, hostile=3, policy=Policy(reveal=reveal))
    assert result.history[-1].metric > 0.95


def test_private_training_stops_at_the_budget():
    strategy = PrivateFedAvg(Gaussian(noise=1, clip=1))
    result = run(strategy, agents=40, rounds=50, budget=Budget(epsilon=12))
    assert result.stopped_by_budget
    assert 0 < len(result.history) < 50
    assert result.history[-1].epsilon <= 12
