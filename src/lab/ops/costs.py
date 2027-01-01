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
        return self.paid_seconds / 3600 * cost.machine_price(cluster.L40S)


def always() -> Day:
    return Day(24 * 3600.0, 0, 0)


def on_demand(arrivals: Iterable[float], start: float = START_SECONDS,
              empty: float = EMPTY_SECONDS) -> Day:  # fmt: skip
    """The first request orders the node; it goes ``empty`` seconds after the last one. The time
    the requests themselves take is left out, it is seconds."""
    paid, orders, late, ready, gone = 0.0, 0, 0, 0.0, float("-inf")
    for t in sorted(arrivals):
        if t > gone:
            ready, orders = t + start, orders + 1
            paid += start + empty
            gone = ready + empty
        elif (until := max(t, ready) + empty) > gone:
            paid += until - gone
            gone = until
        late += t < ready
    return Day(paid, orders, late)


def night(work: float, start: float = START_SECONDS, empty: float = EMPTY_SECONDS) -> Day:
    """One list of ``work`` seconds, begun when the day is over."""
    return Day(start + work + empty, 1, 0)


def api_usd(requests, classes: tuple[str, ...], provider: str = "anthropic") -> float:
    """What the API bills for the requests of ``classes``, without a prompt cache."""
    price, tokens = cost.price_for(cost.DEFAULT_MODELS[provider]), traffic.tokens(requests)
    return sum(tokens[c]["prompt"] * price.input + tokens[c]["reply"] * price.output
               for c in classes) / 1e6  # fmt: skip


def small_nodes() -> float:
    """USD per day of the two nodes without a GPU, which carry the queue and the gateway."""
    return 24 * cluster.ClusterSpec().idle_usd_per_hour()


@dataclass(frozen=True)
class Team:
    """What one department asks of the platform on a working day."""

    replies: int  # reply tokens, wherever they come from
    gpu_seconds: float = 0.0  # work in the night's job
    api: float = 0.0  # USD that the API bills for it

    def times(self, x: float) -> Team:
        """The same department with ``x`` times as many requests."""
        return Team(round(x * self.replies), x * self.gpu_seconds, x * self.api)


def teams(requests) -> dict[str, Team]:
    """The customer's three departments: installers (batches), shop (chat), help desk (tickets)."""
    from lab.infer.costs import night_seconds

    tokens = {c: t["reply"] for c, t in traffic.tokens(requests).items()}
    return {
        "installers": Team(tokens["batch"], gpu_seconds=night_seconds("l40s")),
        "shop": Team(tokens["chat"], api=api_usd(requests, ("chat",))),
        "help desk": Team(tokens["agent"], api=api_usd(requests, ("agent",))),
    }


def platform_usd(members: Collection[Team]) -> float:
    """The platform's bill for a day on which only ``members`` use it: the small nodes run if there
    is anybody, and all work of the night shares one start."""
    work = sum(t.gpu_seconds for t in members)
    gpu = night(work).usd if work else 0.0
    return (small_nodes() if members else 0.0) + gpu + sum(t.api for t in members)


def usd_per_million(use: Mapping[str, Team], x: float = 1.0, all_day: bool = False) -> float:
    """USD per million reply tokens over a working day at ``x`` times the load of ``use``: as the
    platform runs, or with a card that stays ``all_day`` and answers every class."""
    grown = [t.times(x) for t in use.values()]
    usd = always().usd + small_nodes() if all_day else platform_usd(grown)
    return usd / sum(t.replies for t in grown) * 1e6


def by_tokens(use: Mapping[str, Team], bill=platform_usd) -> dict[str, float]:
    """One price per reply token for everybody."""
    price = bill(use.values()) / sum(t.replies for t in use.values())
    return {name: price * t.replies for name, t in use.items()}


def by_cause(use: Mapping[str, Team], bill=platform_usd) -> dict[str, float]:
    """What each one adds to the bill, averaged over every order in which they could have joined
    (the Shapley value). A cost of one member is paid by it, a cost that is there as soon as
    anybody comes is split evenly among those who need it."""
    orders = list(permutations(use))
    share = dict.fromkeys(use, 0.0)
    for order in orders:
        for i, name in enumerate(order):
            before = [use[n] for n in order[:i]]
            share[name] += (bill([*before, use[name]]) - bill(before)) / len(orders)
    return share
