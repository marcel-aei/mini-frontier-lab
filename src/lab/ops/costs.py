"""What a GPU costs per working day in each form of operation (lesson 15.1).

A GPU is paid from the order to the moment its node is gone, whether it computes or not. The
forms differ in what they add to the work: ``always`` pays the night and the weekend's empty
hours, ``on_demand`` a start before the first request and an empty node after the last,
``night`` one start and one empty node for a whole day's list. Prices are list prices, so every
sum here is a calculation; the start and the empty node are measured (run k8s-bringup).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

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
