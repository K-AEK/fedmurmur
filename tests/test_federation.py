from dataclasses import replace

import numpy as np
import pytest

from fedmurmur import (
    Faults,
    Federation,
    GroupTooSmall,
    Policy,
    PolicyViolation,
    ProtocolAborted,
    Reveal,
    SecurityError,
    robust,
)

PEERS = Policy(talk_to_peers=True)


def federation(count=6, **options):
    tags = {f"a{i}": {"region": "north" if i % 2 else "south"} for i in range(count)}
    data = {f"a{i}": float(i) for i in range(count)}
    return Federation(data, **{"seed": 0, "tags": tags, **options})


def test_sum_and_means():
    fed = federation()
    values = fed.cohort().map(lambda a, k: {"x": np.array([a.data, k]), "n": a.data}, 2.0)
    np.testing.assert_allclose(values["x"].sum(), [15, 12], atol=1e-5)
    np.testing.assert_allclose(values["x"].mean(), [2.5, 2], atol=1e-5)
    np.testing.assert_allclose(values["x"].mean(weight=values["n"]), [55 / 15, 2], atol=1e-5)
    assert [entry.kind for entry in fed.audit] == ["sum"] * 3
    assert fed.audit.verify()


def test_default_policy_hides_individual_values():
    values = federation().cohort().map(lambda a: a.data)
    with pytest.raises(PolicyViolation):
        values.reveal()
    with pytest.raises(PolicyViolation):
        values.gossip({f"a{i}": [] for i in range(6)})
    with pytest.raises(PolicyViolation):
        values.deliver()
    with pytest.raises(GroupTooSmall):
        values.only(["a0", "a1"]).sum()


def test_differencing_attack_is_refused():
    """Sum everyone, then everyone but one: the difference would be that agent's value."""
    values = federation().cohort().map(lambda a: {"x": [a.data]})
    values["x"].sum()
    with pytest.raises(PolicyViolation):
        values.only(["a1", "a2", "a3", "a4", "a5"])["x"][0].sum()


def test_scalar_policy():
    fed = federation(policy=Policy(reveal=Reveal.SCALARS))
    values = fed.cohort().map(
        lambda a: {"loss": a.data, "w": np.ones(3), "many": [0.0] * 99, "text": "secret"}
    )
    assert values["loss"].reveal()["a3"] == 3.0
    for part in ("w", "many", "text"):
        with pytest.raises(PolicyViolation):
            values[part].reveal()


def test_tampering_and_replay_are_detected():
    fed = federation()
    seen = []

    def record(envelope):
        seen.append(envelope)
        return envelope

    fed.network.tamper = record
    fed.cohort().broadcast(1.0)
    with pytest.raises(SecurityError, match="replayed"):
        fed.network.deliver(seen[0])
    for change in (
        {"number": 99},
        {"topic": "reveal"},
        {"recipient": "a1"},
        {"sender": "a2"},
        {"sealed": seen[0].sealed[:-1] + bytes([seen[0].sealed[-1] ^ 1])},
    ):
        with pytest.raises(SecurityError):
            fed.network.deliver(replace(seen[0], **change))


def test_agents_obey_only_the_coordinator():
    with pytest.raises(SecurityError):
        federation().network.call("a0", "a1", "reveal", {"handle": "v0", "path": ()})


def test_sums_are_right_or_refused_when_agents_fail():
    fed = federation(count=12, faults=Faults(dropout=0.15))
    finished = aborted = partial = 0
    for _ in range(60):
        values = fed.sample(rate=1).map(lambda a, _: {"ones": 1.0, "x": a.data}, 0.0)
        try:
            total = values.sum()
        except ProtocolAborted:
            aborted += 1
            continue
        finished += 1
        survivors = list(fed.audit)[-1].agents
        partial += len(survivors) < 12
        assert total["ones"] == pytest.approx(len(survivors))
        assert total["x"] == pytest.approx(sum(int(name[1:]) for name in survivors), abs=1e-5)
    assert finished and aborted and partial


def test_sampling_is_repeatable():
    draws = [[federation(seed=s).sample(3).names for _ in range(2)] for s in (1, 1)]
    assert draws[0] == draws[1]
    with pytest.raises(ValueError):
        federation().sample()


def test_groups_and_tags():
    fed = federation()
    assert fed.cohort(region="north").names == ("a1", "a3", "a5")
    sums = {k: c.map(lambda a: a.data).sum() for k, c in fed.cohort().groups("region").items()}
    assert sums == pytest.approx({"south": 6, "north": 9})


def test_private_memory_survives_rounds():
    def count(agent):
        agent.state["calls"] = agent.state.get("calls", 0) + 1
        return float(agent.state["calls"])

    fed = federation()
    fed.cohort().map(count)
    assert fed.cohort().map(count).sum() == pytest.approx(12)


def test_gossip_reaches_the_mean():
    fed = federation(policy=replace(PEERS, reveal=Reveal.SCALARS))
    ring = {f"a{i}": [f"a{(i - 1) % 6}", f"a{(i + 1) % 6}"] for i in range(6)}
    result = fed.cohort().map(lambda a: a.data).gossip(ring, steps=60).reveal()
    assert list(result.values()) == pytest.approx([2.5] * 6, abs=1e-6)


def test_agents_can_write_to_each_other():
    fed = federation(policy=PEERS)
    letters = fed.cohort().map(lambda a: {f"a{(int(a.data) + 1) % 6}": a.data})
    doubled = fed.cohort().map(lambda a, inbox: 2 * sum(inbox.values()), letters.deliver())
    assert doubled.sum() == pytest.approx(30)


def test_robust_rules_resist_outliers():
    rows = np.vstack([np.random.default_rng(0).normal(1, 0.1, (8, 5)), np.full((2, 5), 1e6)])
    for rule in (robust.median, robust.trimmed_mean(0.2), robust.krum(hostile=2, keep=3)):
        np.testing.assert_allclose(rule(rows), 1, atol=0.3)
