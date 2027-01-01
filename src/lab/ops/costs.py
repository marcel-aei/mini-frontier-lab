"""What a GPU costs per working day in each form of operation (lesson 15.1), and who pays (15.15).

A GPU is paid from the order to the moment its node is gone, whether it computes or not. The
forms differ in what they add to the work: ``always`` pays the night and the weekend's empty
hours, ``on_demand`` a start before the first request and an empty node after the last,
``night`` one start and one empty node for a whole day's list. Prices are list prices, so every
sum here is a calculation; the start and the empty node are measured (run k8s-bringup).
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from itertools import permutations

from lab.core import cost
from lab.ops import cluster
from lab.serve import traffic

START_SECONDS = 658.0  # from the order to the first token, no GPU node there (lesson 15.3)
EMPTY_SECONDS = 664.0  # from the last pod's end until the autoscaler has removed the node


@dataclass(frozen=True)
class Day:
    """One form on one working day."""

    paid_seconds: float
    orders: int  # how often a node is ordered
    late: int  # requests that came before the engine was ready

    @property
    def usd(self) -> float:
        raise NotImplementedError


def always() -> Day:
    raise NotImplementedError


def on_demand(arrivals: Iterable[float], start: float = START_SECONDS,
              empty: float = EMPTY_SECONDS) -> Day:  # fmt: skip
    """The first request orders the node; it goes ``empty`` seconds after the last one. The time
    the requests themselves take is left out, it is seconds."""
    raise NotImplementedError


def night(work: float, start: float = START_SECONDS, empty: float = EMPTY_SECONDS) -> Day:
    """One list of ``work`` seconds, begun when the day is over."""
    raise NotImplementedError


def api_usd(requests, classes: tuple[str, ...], provider: str = "anthropic") -> float:
    """What the API bills for the requests of ``classes``, without a prompt cache."""
    raise NotImplementedError


def small_nodes() -> float:
    """USD per day of the two nodes without a GPU, which carry the queue and the gateway."""
    raise NotImplementedError


@dataclass(frozen=True)
class Team:
    """What one department asks of the platform on a working day."""

    replies: int  # reply tokens, wherever they come from
    gpu_seconds: float = 0.0  # work in the night's job
    api: float = 0.0  # USD that the API bills for it

    def times(self, x: float) -> Team:
        """The same department with ``x`` times as many requests."""
        raise NotImplementedError


def teams(requests) -> dict[str, Team]:
    """The customer's three departments: installers (batches), shop (chat), help desk (tickets)."""
    raise NotImplementedError


def platform_usd(members: Collection[Team]) -> float:
    """The platform's bill for a day on which only ``members`` use it: the small nodes run if there
    is anybody, and all work of the night shares one start."""
    raise NotImplementedError


def usd_per_million(use: Mapping[str, Team], x: float = 1.0, all_day: bool = False) -> float:
    """USD per million reply tokens over a working day at ``x`` times the load of ``use``: as the
    platform runs, or with a card that stays ``all_day`` and answers every class."""
    raise NotImplementedError


def by_tokens(use: Mapping[str, Team], bill=platform_usd) -> dict[str, float]:
    """One price per reply token for everybody."""
    raise NotImplementedError


def by_cause(use: Mapping[str, Team], bill=platform_usd) -> dict[str, float]:
    """What each one adds to the bill, averaged over every order in which they could have joined
    (the Shapley value). A cost of one member is paid by it, a cost that is there as soon as
    anybody comes is split evenly among those who need it."""
    raise NotImplementedError
