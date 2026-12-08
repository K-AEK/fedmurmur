"""A record of everything the coordinator has learned about the agents."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

_START = "0" * 64


@dataclass(frozen=True)
class Disclosure:
    kind: str
    """`sum`, `noisy sum` or `reveal`."""
    what: str
    agents: tuple[str, ...]
    previous: str
    digest: str


class AuditLog:
    """Each entry contains the hash of the one before, so history cannot be edited quietly.

    Keep a copy of `head` somewhere else: an attacker who controls the whole log
    could otherwise rewrite it from the start.
    """

    def __init__(self) -> None:
        self._entries: list[Disclosure] = []

    def __iter__(self) -> Iterator[Disclosure]:
        return iter(self._entries)

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def head(self) -> str:
        return self._entries[-1].digest if self._entries else _START

    def record(self, kind: str, what: str, agents: Sequence[str]) -> None:
        names = tuple(sorted(agents))
        digest = _digest(kind, what, names, self.head)
        self._entries.append(Disclosure(kind, what, names, self.head, digest))

    def verify(self) -> bool:
        previous = _START
        for entry in self._entries:
            expected = _digest(entry.kind, entry.what, entry.agents, previous)
            if entry.previous != previous or entry.digest != expected:
                return False
            previous = entry.digest
        return True


def _digest(kind: str, what: str, agents: tuple[str, ...], previous: str) -> str:
    return hashlib.sha256(json.dumps([kind, what, agents, previous]).encode()).hexdigest()
