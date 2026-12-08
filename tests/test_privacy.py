import dataclasses
import math

import numpy as np
import pytest

from fedmurmur import (
    Budget,
    BudgetExhausted,
    Federation,
    Gaussian,
    Policy,
    PolicyViolation,
    Reveal,
)
from fedmurmur.audit import AuditLog
from fedmurmur.privacy import Accountant, gaussian_rdp


@pytest.mark.parametrize("rate", [0.01, 0.2, 1.0])
def test_rdp_matches_numerical_integration(rate):
    noise, order = 1.5, 8
    x = np.linspace(-40, 60, 400_001)
    density = np.exp(-(x**2) / (2 * noise**2)) / (noise * math.sqrt(2 * math.pi))
    ratio = 1 - rate + rate * np.exp((2 * x - 1) / (2 * noise**2))
    expected = math.log(np.sum(density * ratio**order) * (x[1] - x[0])) / (order - 1)
    assert gaussian_rdp(noise, rate, order) == pytest.approx(expected, rel=1e-6)


def test_epsilon_is_a_tight_upper_bound():
    """The exact epsilon of one release with noise 1 and delta 1e-5 is 4.377."""
    accountant = Accountant(Budget(epsilon=10))
    assert accountant.epsilon == 0
    accountant.charge(noise=1, sampling_rate=1)
    assert 4.377 < accountant.epsilon < 4.9


def test_budget_stops_releases():
    accountant = Accountant(Budget(epsilon=5))
    accountant.charge(1, 1)
    spent = accountant.epsilon
    with pytest.raises(BudgetExhausted):
        accountant.charge(1, 1)
    assert accountant.epsilon == spent


def federation(count=20, **options):
    return Federation({f"a{i}": float(i) for i in range(count)}, seed=0, **options)


def test_noise_has_the_announced_scale_and_outliers_are_clipped():
    fed = federation()
    outlier = fed.cohort().map(lambda a: np.full(4000, 1e6 if a.name == "a0" else 0.0))
    total = outlier.sum(privacy=Gaussian(noise=2, clip=3))
    assert np.std(total) == pytest.approx(6, rel=0.1)
    assert abs(np.mean(total)) < 0.6


def test_budget_forbids_exact_releases():
    fed = federation(budget=Budget(5))
    values = fed.cohort().map(lambda a: a.data)
    with pytest.raises(PolicyViolation):
        values.sum()
    for leaky in (Policy(reveal=Reveal.SCALARS), Policy(talk_to_peers=True)):
        with pytest.raises(ValueError):
            federation(budget=Budget(5), policy=leaky)


def test_amplification_is_used_once_per_sample():
    """Two releases from one hidden sample are correlated, so the discount cannot apply twice."""
    fed = federation(budget=Budget(50))
    sample = fed.sample(rate=0.5)
    values = sample.map(lambda a: a.data)
    values.sum(privacy=Gaussian(5, 1))
    with pytest.raises(PolicyViolation):
        values.sum(privacy=Gaussian(5, 1))
    with pytest.raises(PolicyViolation):
        values.only(sample.names[:8]).sum(privacy=Gaussian(5, 1))


def test_audit_log_detects_edits():
    log = AuditLog()
    for i in range(3):
        log.record("sum", f"v{i}", ["b", "a"])
    assert log.verify()
    log._entries[1] = dataclasses.replace(log._entries[1], agents=("a",))
    assert not log.verify()
