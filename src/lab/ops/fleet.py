"""A simulated fleet: several replicas of chapter 14's engine behind the gateway, with an
autoscaler and replicas that take a cold start's time to come.

Every replica is chapter 13's scheduler with the production engine's step times; the gateway's choice
(``lab.ops.pod.gateway.pick``) and the autoscaler's rule (``lab.ops.pod.scaler``) are the programs that
run in the cluster. Simulated are the time of a step and of a start.

``SIGNALS`` are what an autoscaler could look at, each summed over the replicas that serve:

* ``gpu``: the share of the last interval in which the GPU was computing;
* ``waiting``: requests that no replica has begun;
* ``cache``: the share of the cache's blocks in use;
* ``open``: requests sent and not finished, which the gateway knows without asking an engine.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace

from lab.infer.disagg import Pool
from lab.ops.pod.gateway import pick, prefix_of
from lab.ops.pod.scaler import Scaler
from lab.serve.blocks import BlockAllocator
from lab.serve.engine import Done, _done
from lab.serve.scheduler import Request, Scheduler


class Replica(Pool):
    """One engine, from the order until it has gone."""

    def __init__(self, name: str, model, engine: dict, ordered: float, ready: float):
        raise NotImplementedError

    @property
    def open(self) -> int:
        raise NotImplementedError

    def busy_share(self, since: float, now: float) -> float:
        """The share of ``since`` to ``now`` spent in steps."""
        raise NotImplementedError


SIGNALS: dict[str, Callable[[Replica, float, float], float]] = {
    "gpu": lambda r, since, now: r.busy_share(since, now),
    "waiting": lambda r, since, now: len(r.coming) + len(r.scheduler.waiting),
    "cache": lambda r, since, now: r.scheduler.allocator.used / r.scheduler.allocator.num_blocks,
    "open": lambda r, since, now: r.open,
}


@dataclass
class Run:
    done: list[Done] = field(default_factory=list)
    replicas: list[Replica] = field(default_factory=list)
    # one row per look: time, replicas ordered, replicas serving, and every signal
    looks: list[dict] = field(default_factory=list)

    def gpu_seconds(self, end: float) -> float:
        """Paid seconds: from the order of a replica until it is gone."""
        raise NotImplementedError


def run(requests: Iterable[Request], model, engine: dict, scaler: Scaler, signal: str = "open",
        start_seconds: float = 300.0, every: float = 15.0) -> Run:  # fmt: skip
    """Serve ``requests``; the fleet begins with ``scaler.least`` replicas that are ready."""
    raise NotImplementedError


def _head(r: Request) -> list[int]:
    raise NotImplementedError
