"""What an agent is willing to disclose. Agents check this, not the coordinator."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum


class Reveal(IntEnum):
    """The most detailed thing an agent will show the coordinator."""

    AGGREGATES = 0
    """Only sums over a group. The coordinator never sees one agent's value."""
    SCALARS = 1
    """Also a few individual numbers, such as a loss. Needed by DASA."""
    EVERYTHING = 2
    """Also individual updates. Needed by robust rules such as the median."""


@dataclass(frozen=True)
class Policy:
    """The default is the strictest setting: secure sums over at least three agents."""

    reveal: Reveal = Reveal.AGGREGATES
    min_group: int = 3
    """Smallest group whose sum may be disclosed."""
    talk_to_peers: bool = False
    """Whether values may be sent directly to other agents."""

    def __post_init__(self) -> None:
        if self.min_group < 2:
            raise ValueError("A group of one hides nothing: min_group must be at least 2")
