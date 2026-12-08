"""An in-memory network that behaves like a hostile one.

Every message is encrypted, authenticated and numbered, even though sender and
recipient share a process. Agents can drop out, and tests can tamper with
traffic, so programs meet the failures they would meet in production.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Protocol

import numpy as np

from .errors import SecurityError, Unreachable
from .identity import Card, Identity
from .tree import Tree, decode, encode


@dataclass(frozen=True)
class Envelope:
    """What an eavesdropper sees."""

    sender: str
    recipient: str
    topic: str
    number: int
    sealed: bytes

    @property
    def context(self) -> bytes:
        return encode([self.sender, self.recipient, self.topic, self.number])


class Endpoint(Protocol):
    identity: Identity

    def handle(self, sender: str, topic: str, body: Tree) -> Tree: ...


@dataclass(frozen=True)
class Faults:
    """Failures to inject. `dropout` is the chance that an agent fails during a round."""

    dropout: float = 0.0

    def __post_init__(self) -> None:
        if not 0 <= self.dropout <= 1:
            raise ValueError("dropout must be between 0 and 1")


@dataclass
class Traffic:
    messages: int = 0
    bytes: int = 0


# A failing agent answers up to this many messages first, so failures hit every protocol phase.
_LONGEST_LIFE = 6


class Network:
    def __init__(self, faults: Faults, rng: np.random.Generator) -> None:
        self.traffic = Traffic()
        self.tamper: Callable[[Envelope], Envelope] | None = None
        self._endpoints: dict[str, Endpoint] = {}
        self._sent: dict[tuple[str, str], int] = {}
        self._received: dict[tuple[str, str], int] = {}
        self._faults = faults
        self._rng = rng
        self._answers_left: dict[str, int] = {}

    def join(self, endpoint: Endpoint) -> None:
        name = endpoint.identity.card.name
        if name in self._endpoints:
            raise ValueError(f"Two agents are called {name!r}")
        self._endpoints[name] = endpoint

    def card(self, name: str) -> Card:
        """Look up a public identity. This directory is trusted."""
        return self._endpoints[name].identity.card

    def start_round(self, agents: Iterable[str]) -> None:
        """Bring everyone back online, then decide who will fail and when."""
        self._answers_left = {
            name: int(self._rng.integers(_LONGEST_LIFE))
            for name in agents
            if self._rng.random() < self._faults.dropout
        }

    def call(self, sender: str, recipient: str, topic: str, body: Tree) -> Tree:
        """Send a request and return the reply."""
        if recipient in self._answers_left:
            if self._answers_left[recipient] <= 0:
                raise Unreachable(f"{recipient} is offline")
            self._answers_left[recipient] -= 1
        request = self._transmit(sender, recipient, topic, body)
        answer = self._endpoints[recipient].handle(sender, topic, request)
        return self._transmit(recipient, sender, topic, answer)

    def send(self, sender: str, recipient: str, topic: str, body: Tree) -> Tree:
        """Send a one-way message and return it as the recipient received it."""
        return self._transmit(sender, recipient, topic, body)

    def _transmit(self, sender: str, recipient: str, topic: str, body: Tree) -> Tree:
        route = (sender, recipient)
        self._sent[route] = self._sent.get(route, 0) + 1
        blank = Envelope(sender, recipient, topic, self._sent[route], b"")
        identity = self._endpoints[sender].identity
        sealed = identity.seal(self.card(recipient), encode(body), blank.context)
        envelope = replace(blank, sealed=sealed)
        self.traffic.messages += 1
        self.traffic.bytes += len(sealed)
        return self.deliver(self.tamper(envelope) if self.tamper else envelope)

    def deliver(self, envelope: Envelope) -> Tree:
        """Open an envelope at its destination, rejecting forgeries and replays."""
        route = (envelope.sender, envelope.recipient)
        recipient = self._endpoints[envelope.recipient].identity
        plaintext = recipient.open(self.card(envelope.sender), envelope.sealed, envelope.context)
        if envelope.number <= self._received.get(route, 0):
            raise SecurityError(f"{envelope.recipient} rejected a replayed message")
        self._received[route] = envelope.number
        return decode(plaintext)
