"""An agent: an identity, private data, and a policy it enforces itself."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .errors import GroupTooSmall, PolicyViolation, SecurityError
from .identity import Card, Identity
from .policy import Policy, Reveal
from .privacy import clip_by_norm
from .secagg import Party
from .tree import Path, Tree, at, leaves, ravel, shape_of, tree_map

_MAX_SCALARS = 8


@dataclass
class Context:
    """What a local function can use while it runs inside an agent."""

    name: str
    data: Any
    rng: np.random.Generator
    tags: Mapping[str, str]
    state: dict[str, Any] = field(default_factory=dict)
    """Private memory that survives between rounds."""


type LocalFunction = Callable[..., Tree]
type Attack = Callable[[Context, Tree], Tree]


class Agent:
    """Holds values by handle and answers requests about them, if its policy allows."""

    def __init__(
        self, context: Context, policy: Policy, card_of: Callable[[str], Card], coordinator: str
    ) -> None:
        self.context = context
        self.identity = Identity(context.name)
        self.policy = policy
        self.attack: Attack | None = None
        """Simulates a compromised agent: rewrites the result of every local function."""
        self._card_of = card_of
        self._coordinator = coordinator
        self._values: dict[str, Tree] = {}
        self._released: dict[tuple[str, Path], frozenset[str]] = {}
        self._party: Party | None = None
        self._pending: list[tuple[str, Path]] = []

    def compute(self, function: LocalFunction, arguments: list[str], result: str) -> None:
        """Run a local function on stored values and keep its result here."""
        output = function(self.context, *(self._values[handle] for handle in arguments))
        self._values[result] = self.attack(self.context, output) if self.attack else output

    def store(self, handle: str, value: Tree) -> None:
        self._values[handle] = value

    def forget(self, handle: str) -> None:
        self._values.pop(handle, None)
        self._released = {key: g for key, g in self._released.items() if key[0] != handle}

    def require_peer_access(self) -> None:
        if not self.policy.talk_to_peers:
            raise PolicyViolation(f"{self.context.name} does not send values to other agents")

    def value_for_peer(self, handle: str, path: Path) -> Tree:
        self.require_peer_access()
        return at(self._values[handle], path)

    def handle(self, sender: str, topic: str, body: Tree) -> Tree:
        """Answer a message. Only the coordinator may ask for anything."""
        if sender != self._coordinator:
            raise SecurityError(f"{sender} is not the coordinator")
        match topic:
            case "store":
                self.store(body["handle"], body["value"])
                return None
            case "reveal":
                return self._reveal(body["handle"], body["path"])
            case "sum.advertise":
                return self._start_sum(body["session"], body["group"])
            case "sum.share":
                return self._sum.share(body["adverts"])
            case "sum.mask":
                return self._mask(body)
            case "sum.consent":
                return self._sum.consent(body["survivors"])
            case "sum.unmask":
                return self._unmask(body["consents"])
        raise SecurityError(f"Unknown request {topic!r}")

    def _reveal(self, handle: str, path: Path) -> Tree:
        value = at(self._values[handle], path)
        if self.policy.reveal == Reveal.AGGREGATES:
            raise PolicyViolation(f"{self.context.name} only takes part in sums")
        if self.policy.reveal == Reveal.SCALARS:
            found = [leaf for _, leaf in leaves(value)]
            numeric = all(isinstance(leaf, int | float | np.number) for leaf in found)
            if len(found) > _MAX_SCALARS or not numeric:
                raise PolicyViolation(f"{self.context.name} only reveals a few single numbers")
            return tree_map(float, value)
        return value

    @property
    def _sum(self) -> Party:
        if self._party is None:
            raise SecurityError("No secure sum is in progress")
        return self._party

    def _start_sum(self, session: bytes, group: list[str]) -> Tree:
        if len(group) < self.policy.min_group:
            raise GroupTooSmall(
                f"{self.context.name} only joins sums of {self.policy.min_group} agents or more, "
                f"not {len(group)}"
            )
        self._party = Party(self.identity, self._card_of, session, group, self.policy.min_group)
        return self._party.advertise()

    def _mask(self, request: Tree) -> Tree:
        """Build this agent's contribution: weight times value, followed by the weight."""
        handle, path, weight_path = request["handle"], request["path"], request["weight_path"]
        value = at(self._values[handle], path)
        vector = ravel(value)
        used = [(handle, (*path, *leaf)) for leaf, _ in leaves(value)]
        if request["clip"] is not None:
            vector = clip_by_norm(vector, request["clip"])
        if weight_path is not None:
            weight = float(at(self._values[handle], weight_path))
            vector = np.append(vector * weight, weight)
            used.append((handle, weight_path))
        self._pending = used
        return {"masked": self._sum.mask(request["inbox"], vector), "shape": shape_of(value)}

    def _unmask(self, consents: dict[str, bytes]) -> Tree:
        """Release a value inside one group only.

        Summing the same value over two groups that differ by one agent would
        expose that agent's value as the difference.
        """
        group = self._sum.survivors
        if any(self._released.get(leaf, group) != group for leaf in self._pending):
            raise PolicyViolation(f"{self.context.name} already released this in another group")
        shares = self._sum.unmask(consents)
        self._released.update(dict.fromkeys(self._pending, group))
        self._party = None
        return shares
