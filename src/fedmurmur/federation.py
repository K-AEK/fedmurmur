"""Federated programs: choose agents, run code next to their data, release results."""

from __future__ import annotations

import itertools
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np

from .agent import Agent, Context, LocalFunction
from .audit import AuditLog
from .errors import PolicyViolation, ProtocolAborted, SecurityError, Unreachable
from .identity import Identity
from .network import Faults, Network, Traffic
from .policy import Policy, Reveal
from .privacy import Accountant, Budget, Gaussian
from .robust import Rule
from .secagg import Coordinator, rounding_error
from .tree import Path, Tree, Vector, ravel, shape_of, unravel

COORDINATOR = "coordinator"


class Federation:
    """A coordinator and its agents.

    Args:
        data: The private data of each agent, by agent name.
        policy: What agents agree to disclose. The default allows only secure sums.
        tags: Optional labels for each agent, such as a region or a role.
        budget: Total privacy budget. When set, every release must carry noise.
        faults: Failures to simulate.
        seed: Makes sampling, failures and local randomness repeatable. Keys and
            privacy noise always come from the operating system.
        workers: Number of threads that run local functions.
    """

    def __init__(
        self,
        data: Mapping[str, Any],
        *,
        policy: Policy | None = None,
        tags: Mapping[str, Mapping[str, str]] | None = None,
        budget: Budget | None = None,
        faults: Faults | None = None,
        seed: int | None = None,
        workers: int | None = None,
    ) -> None:
        policy = policy or Policy()
        if budget and policy.reveal != Reveal.AGGREGATES:
            raise ValueError("A privacy budget requires Reveal.AGGREGATES")
        if budget and policy.talk_to_peers:
            raise ValueError("A privacy budget does not cover values sent to peers")
        sampling, failures, local = np.random.SeedSequence(seed).spawn(3)
        self.audit = AuditLog()
        self.accountant = Accountant(budget) if budget else None
        self.network = Network(faults or Faults(), np.random.default_rng(failures))
        self.identity = Identity(COORDINATOR)
        self.network.join(self)
        self._rng = np.random.default_rng(sampling)
        self._workers = workers
        self._handles = itertools.count()
        self._agents: dict[str, Agent] = {}
        for (name, private), stream in zip(data.items(), local.spawn(len(data)), strict=True):
            context = Context(
                name, private, np.random.default_rng(stream), dict((tags or {}).get(name, {}))
            )
            self._agents[name] = Agent(context, policy, self.network.card, COORDINATOR)
            self.network.join(self._agents[name])

    @property
    def traffic(self) -> Traffic:
        return self.network.traffic

    def handle(self, sender: str, topic: str, body: Tree) -> Tree:
        raise SecurityError("The coordinator does not answer requests")

    def agent(self, name: str) -> Agent:
        """Direct access to one agent, for setting up a simulation or a test."""
        return self._agents[name]

    def cohort(self, **tags: str) -> Cohort:
        """Every agent, or those whose tags match, such as `cohort(region="north")`."""
        return Cohort(self, self._matching(tags))

    def sample(self, count: int | None = None, *, rate: float | None = None, **tags: str) -> Cohort:
        """Start a new round with random agents.

        Pass `count` for a fixed number, or `rate` to include each agent
        independently. Only `rate` earns the privacy amplification of sampling.
        """
        if (count is None) == (rate is None):
            raise ValueError("Pass either count or rate")
        names = self._matching(tags)
        self.network.start_round(self._agents)
        if count is not None:
            if not 1 <= count <= len(names):
                raise ValueError(f"Cannot sample {count} of {len(names)} agents")
            chosen = self._rng.choice(len(names), count, replace=False)
            return Cohort(self, [names[i] for i in sorted(chosen)])
        assert rate is not None
        if not 0 < rate <= 1:
            raise ValueError("rate must be in (0, 1]")
        picked = [name for name in names if self._rng.random() < rate]
        return Cohort(self, picked, rate=rate, population=len(names), draw=Draw(rate))

    def _matching(self, tags: Mapping[str, str]) -> list[str]:
        return [
            name
            for name, agent in self._agents.items()
            if tags.items() <= dict(agent.context.tags).items()
        ]

    def new_handle(self) -> str:
        return f"v{next(self._handles)}"

    def ask(self, names: Iterable[str], topic: str, body: Callable[[str], Tree]) -> dict[str, Tree]:
        """Send each agent a request, and return the replies of those still online."""
        replies = {}
        for name in names:
            try:
                replies[name] = self.network.call(COORDINATOR, name, topic, body(name))
            except Unreachable:
                continue
        return replies

    def run(self, names: Sequence[str], job: Callable[[Agent], None]) -> None:
        """Run a job inside several agents at once."""
        with ThreadPoolExecutor(self._workers) as pool:
            list(pool.map(job, (self._agents[name] for name in names)))


@dataclass
class Draw:
    """One random draw of agents. Its privacy amplification is valid for one release only."""

    rate: float
    used: bool = False


class Cohort:
    """The agents taking part in a round."""

    def __init__(
        self,
        federation: Federation,
        names: Sequence[str],
        *,
        rate: float = 1.0,
        population: int | None = None,
        draw: Draw | None = None,
    ) -> None:
        self.federation = federation
        self.names = tuple(names)
        self.rate = rate
        self.draw = draw
        self.expected_size = rate * (len(names) if population is None else population)

    def __len__(self) -> int:
        return len(self.names)

    def __iter__(self) -> Iterator[str]:
        return iter(self.names)

    def only(self, names: Iterable[str]) -> Cohort:
        """A smaller cohort. Loses the benefit of random sampling."""
        wanted = set(names)
        names = [name for name in self.names if name in wanted]
        return Cohort(self.federation, names, draw=self.draw)

    def groups(self, tag: str) -> dict[str, Cohort]:
        """Split by the value of a tag, for example to aggregate region by region."""
        found: dict[str, list[str]] = {}
        for name in self.names:
            value = self.federation.agent(name).context.tags[tag]
            found.setdefault(value, []).append(name)
        return {v: Cohort(self.federation, names, draw=self.draw) for v, names in found.items()}

    def broadcast(self, value: Tree) -> Placed:
        """Send a value to every agent. Agents that are offline are left out."""
        handle = self.federation.new_handle()
        reached = self.federation.ask(
            self.names, "store", lambda _: {"handle": handle, "value": value}
        )
        return Placed(self, tuple(reached), handle)

    def map(self, function: LocalFunction, *arguments: Placed | Tree) -> Placed:
        """Run `function(context, *arguments)` inside every agent.

        Plain arguments are broadcast first. The results stay with the agents.
        """
        placed = [a if isinstance(a, Placed) else self.broadcast(a) for a in arguments]
        if any(argument.path for argument in placed):
            raise ValueError("Pass whole values to map, and select the part inside the function")
        names = [n for n in self.names if all(n in argument.names for argument in placed)]
        handle = self.federation.new_handle()
        inputs = [argument.handle for argument in placed]
        self.federation.run(names, lambda agent: agent.compute(function, inputs, handle))
        for argument, original in zip(placed, arguments, strict=True):
            if argument is not original:
                argument.discard()
        return Placed(self, tuple(names), handle)


class Placed:
    """A value that exists once per agent and has not left them.

    This object holds only a handle. The single way to obtain data from it is to
    ask the agents, and they apply their own policy.
    """

    def __init__(
        self, cohort: Cohort, names: tuple[str, ...], handle: str, path: Path = ()
    ) -> None:
        self.cohort = cohort
        self.names = names
        self.handle = handle
        self.path = path

    def __repr__(self) -> str:
        return f"<Placed {self._label} on {len(self.names)} agents>"

    def __getitem__(self, key: str | int) -> Placed:
        """Refer to one part of the value, such as `updates["delta"]`."""
        return Placed(self.cohort, self.names, self.handle, (*self.path, key))

    @property
    def _label(self) -> str:
        return "/".join(map(str, (self.handle, *self.path)))

    def only(self, names: Iterable[str]) -> Placed:
        """Keep some of the agents."""
        wanted = set(names)
        kept = tuple(name for name in self.names if name in wanted)
        return Placed(self.cohort.only(kept), kept, self.handle, self.path)

    def discard(self) -> None:
        """Tell agents that this value is no longer needed."""
        for name in self.names:
            self.cohort.federation.agent(name).forget(self.handle)

    def sum(self, *, privacy: Gaussian | None = None) -> Tree:
        """Secure sum: the coordinator sees the total and no individual value."""
        total, _, shape = self._secure_sum(None, privacy)
        return unravel(total, shape)

    def mean(self, *, weight: Placed | None = None, privacy: Gaussian | None = None) -> Tree:
        """Secure mean, optionally weighted by another part of the same value.

        With `privacy`, the sum is divided by the expected cohort size rather
        than the real one, because the real size is itself private.
        """
        if weight is None:
            total, count, shape = self._secure_sum(None, privacy)
            return unravel(total / (self.cohort.expected_size if privacy else count), shape)
        if privacy:
            raise ValueError("A private mean cannot be weighted")
        if weight.handle != self.handle:
            raise ValueError("The weight must come from the same local result as the value")
        total, _, shape = self._secure_sum(weight.path, None)
        if total[-1] <= 0:
            raise ValueError("The weights must have a positive sum")
        return unravel(total[:-1] / total[-1], shape)

    def reveal(self) -> dict[str, Tree]:
        """Ask each agent for its own value. Needs a permissive policy."""
        federation = self.cohort.federation
        values = federation.ask(
            self.names, "reveal", lambda _: {"handle": self.handle, "path": self.path}
        )
        federation.audit.record("reveal", self._label, tuple(values))
        return values

    def aggregate(self, rule: Rule) -> Tree:
        """Merge individual values with a robust rule. Needs `Reveal.EVERYTHING`."""
        values = list(self.reveal().values())
        if not values:
            raise ProtocolAborted("No agent answered")
        shape = shape_of(values[0])
        if any(shape_of(value) != shape for value in values):
            raise SecurityError("Agents sent values of different shapes")
        rows = np.stack([ravel(value) for value in values])
        return unravel(rule(rows[np.isfinite(rows).all(axis=1)]), shape)

    def deliver(self) -> Placed:
        """Let agents write to each other. Needs `talk_to_peers`.

        Each agent's value must be a dict from recipient to message. The result
        is each agent's inbox, a dict from sender to message.
        """
        federation = self.cohort.federation
        inboxes: dict[str, dict[str, Tree]] = {name: {} for name in self.names}
        for sender in self.names:
            outbox = federation.agent(sender).value_for_peer(self.handle, self.path)
            for recipient, message in outbox.items():
                if recipient in inboxes:
                    received = federation.network.send(sender, recipient, "peer", message)
                    inboxes[recipient][sender] = received
        handle = federation.new_handle()
        for name, inbox in inboxes.items():
            federation.agent(name).store(handle, inbox)
        return Placed(self.cohort, self.names, handle)

    def gossip(self, neighbours: Mapping[str, Sequence[str]], steps: int = 1) -> Placed:
        """Average with neighbours, with no coordinator in the loop.

        Every step moves each agent towards its neighbours, using Metropolis
        weights, which preserve the overall mean. Needs `talk_to_peers`.
        """
        federation = self.cohort.federation
        links = {name: [n for n in neighbours[name] if n in self.names] for name in self.names}
        if any(name not in links[peer] for name in links for peer in links[name]):
            raise ValueError("Neighbours must list each other")
        own = {n: federation.agent(n).value_for_peer(self.handle, self.path) for n in self.names}
        shapes = {name: shape_of(value) for name, value in own.items()}
        current = {name: ravel(value) for name, value in own.items()}
        for _ in range(steps):
            moved = {}
            for name in self.names:
                change = np.zeros_like(current[name])
                for peer in links[name]:
                    received = federation.network.send(peer, name, "peer", current[peer])
                    share = 1 / (1 + max(len(links[name]), len(links[peer])))
                    change += share * (received - current[name])
                moved[name] = current[name] + change
            current = moved
        handle = federation.new_handle()
        for name in self.names:
            federation.agent(name).store(handle, unravel(current[name], shapes[name]))
        return Placed(self.cohort, self.names, handle)

    def _secure_sum(
        self, weight_path: Path | None, privacy: Gaussian | None
    ) -> tuple[Vector, int, Any]:
        federation = self.cohort.federation
        if federation.accountant and not privacy:
            raise PolicyViolation(
                "This federation has a privacy budget: pass privacy=Gaussian(...)"
            )
        if federation.accountant and privacy:
            draw = self.cohort.draw
            if draw and draw.rate < 1 and draw.used:
                raise PolicyViolation(
                    "A random sample supports one private release: "
                    "release everything together, or draw a new sample"
                )
            # Charged before running, because even a failed attempt says something.
            federation.accountant.charge(privacy.noise, self.cohort.rate)
            if draw:
                draw.used = True

        group = list(self.names)
        protocol = Coordinator(federation.network.card, group)
        adverts = federation.ask(
            group, "sum.advertise", lambda _: {"session": protocol.session, "group": group}
        )
        outboxes = federation.ask(adverts, "sum.share", lambda _: {"adverts": adverts})
        uploads = federation.ask(
            outboxes,
            "sum.mask",
            lambda name: {
                "handle": self.handle,
                "path": self.path,
                "weight_path": weight_path,
                "clip": privacy.clip if privacy else None,
                "inbox": {peer: box[name] for peer, box in outboxes.items() if peer != name},
            },
        )
        survivors = list(uploads)
        consents = federation.ask(survivors, "sum.consent", lambda _: {"survivors": survivors})
        answers = federation.ask(consents, "sum.unmask", lambda _: {"consents": consents})
        if not answers:
            raise ProtocolAborted("No agent stayed to unmask the sum")

        shape = next(iter(uploads.values()))["shape"]
        if any(upload["shape"] != shape for upload in uploads.values()):
            raise SecurityError("Agents sent values of different shapes")
        masked = {name: upload["masked"] for name, upload in uploads.items()}
        total = protocol.total(adverts, list(outboxes), masked, answers)
        if privacy:
            sensitivity = privacy.clip + rounding_error(total.size)
            noise = np.random.default_rng(int.from_bytes(os.urandom(32)))
            total = total + noise.normal(0, privacy.noise * sensitivity, total.size)
        federation.audit.record("noisy sum" if privacy else "sum", self._label, survivors)
        return total, len(survivors), shape
