"""The protocol on its own, including a coordinator and agents that cheat."""

import itertools

import numpy as np
import pytest

from fedmurmur import ProtocolAborted, SecurityError, shamir
from fedmurmur.identity import Identity
from fedmurmur.secagg import Coordinator, Party, from_fixed_point, threshold_for, to_fixed_point


class Session:
    def __init__(self, size=6, min_group=3):
        self.names = [f"agent-{i}" for i in range(size)]
        identities = {name: Identity(name) for name in self.names}
        self.card_of = lambda name: identities[name].card
        self.coordinator = Coordinator(self.card_of, self.names)
        session = self.coordinator.session
        self.parties = {
            name: Party(identity, self.card_of, session, self.names, min_group)
            for name, identity in identities.items()
        }
        self.values = {name: np.array([i, -i / 4, 1.0]) for i, name in enumerate(self.names)}

    def share(self, missing=()):
        self.adverts = {n: p.advertise() for n, p in self.parties.items() if n not in missing}
        self.outboxes = {n: self.parties[n].share(self.adverts) for n in self.adverts}

    def mask(self, missing=()):
        self.masked = {}
        for name in self.outboxes:
            if name not in missing:
                inbox = {p: box[name] for p, box in self.outboxes.items() if p != name}
                self.masked[name] = self.parties[name].mask(inbox, self.values[name])

    def consent(self):
        survivors = list(self.masked)
        self.consents = {n: self.parties[n].consent(survivors) for n in survivors}

    def total(self, answers):
        return self.coordinator.total(self.adverts, list(self.outboxes), self.masked, answers)


def test_shamir_threshold():
    secret = bytes(range(32))
    shares = shamir.split(secret, 5, 3)
    for chosen in itertools.combinations(shares, 3):
        assert shamir.combine({x: shares[x] for x in chosen}) == secret
    assert shamir.combine({x: shares[x] for x in (1, 2)}) != secret


def test_fixed_point_limits():
    values = np.array([0.1, -3.5, 1e6])
    np.testing.assert_allclose(from_fixed_point(to_fixed_point(values, 100)), values, atol=1e-7)
    for bad in (np.nan, np.inf, 1e12):
        with pytest.raises(ValueError):
            to_fixed_point(np.array([bad]), 100)


@pytest.mark.parametrize("phase", ["none", "advertise", "mask", "consent", "unmask"])
def test_sum_is_exact_whenever_one_agent_drops_out(phase):
    s = Session()
    lost = "agent-2"
    s.share(missing=[lost] if phase == "advertise" else [])
    s.mask(missing=[lost] if phase == "mask" else [])
    s.consent()
    if phase == "consent":
        del s.consents[lost]
    answering = [n for n in s.consents if not (phase == "unmask" and n == lost)]
    answers = {n: s.parties[n].unmask(s.consents) for n in answering}
    expected = sum(s.values[name] for name in s.masked)
    np.testing.assert_allclose(s.total(answers), expected, atol=1e-6)


def test_uploads_look_random():
    s = Session()
    s.values = {name: np.zeros(20_000) for name in s.names}
    s.share()
    s.mask()
    ones = np.unpackbits(s.masked["agent-0"].view(np.uint8)).mean()
    assert abs(ones - 0.5) < 0.005


def test_too_many_dropouts_abort():
    s = Session(size=6)
    assert threshold_for(6) == 5
    s.share()
    s.mask(missing=["agent-0", "agent-1"])
    with pytest.raises(ProtocolAborted):
        s.consent()


def test_coordinator_cannot_swap_keys():
    s = Session()
    s.adverts = {n: p.advertise() for n, p in s.parties.items()}
    s.adverts["agent-1"] = {**s.adverts["agent-1"], "key": Identity("fake").card.exchange_key}
    with pytest.raises(SecurityError):
        s.parties["agent-0"].share(s.adverts)


def test_coordinator_cannot_tell_two_stories_about_survivors():
    """Telling some agents that X survived and others that X dropped out would expose X."""
    s = Session()
    s.share()
    s.mask()
    everyone, without_x = s.names, s.names[1:]
    consents = {n: s.parties[n].consent(everyone) for n in s.names[:3]}
    consents |= {n: s.parties[n].consent(without_x) for n in s.names[3:]}
    for name in s.names[1:]:
        with pytest.raises((SecurityError, ProtocolAborted)):
            s.parties[name].unmask({n: c for n, c in consents.items() if n != "agent-0"})


def test_agents_refuse_to_repeat_steps():
    s = Session()
    s.share()
    s.mask()
    s.consent()
    party = s.parties["agent-0"]
    party.unmask(s.consents)
    inbox = {p: box["agent-0"] for p, box in s.outboxes.items() if p != "agent-0"}
    for again in (
        lambda: party.share(s.adverts),
        lambda: party.mask(inbox, s.values["agent-0"]),
        lambda: party.consent(s.names[:5]),
        lambda: party.unmask(s.consents),
    ):
        with pytest.raises(SecurityError):
            again()


def test_wrong_shares_are_detected():
    s = Session()
    s.share()
    s.mask()
    s.consent()
    answers = {n: s.parties[n].unmask(s.consents) for n in s.consents}
    answers["agent-0"]["seeds"]["agent-3"] = bytes(33)
    with pytest.raises(SecurityError):
        s.total(answers)
