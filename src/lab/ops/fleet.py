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
        allocator = BlockAllocator(
            engine["num_blocks"], engine["block_size"], share=engine["prefix_cache"]
        )
        super().__init__(Scheduler(allocator, max_seqs=engine["max_seqs"],
                                   max_tokens=engine["max_batched_tokens"], chunk=True), model)  # fmt: skip
        self.name, self.ordered, self.ready, self.clock = name, ordered, ready, ready
        self.leaving: float | None = None
        self.gone: float | None = None

    @property
    def open(self) -> int:
        return len(self.coming) + len(self.scheduler.running) + len(self.scheduler.waiting)

    def busy_share(self, since: float, now: float) -> float:
        """The share of ``since`` to ``now`` spent in steps."""
        busy = 0.0
        for s in reversed(self.steps):
            if s.at + s.seconds <= since:
                break
            busy += max(0.0, min(now, s.at + s.seconds) - max(since, s.at))
        return busy / (now - since)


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
        return sum((r.gone or end) - r.ordered for r in self.replicas)


def run(requests: Iterable[Request], model, engine: dict, scaler: Scaler, signal: str = "open",
        start_seconds: float = 300.0, every: float = 15.0) -> Run:  # fmt: skip
    """Serve ``requests``; the fleet begins with ``scaler.least`` replicas that are ready."""
    out, count = Run(), 0
    followers: dict[str, list[Request]] = {}
    coming: list[tuple[float, int, Request]] = []
    for r in requests:
        r = replace(r, reply=None, priority=0)  # as chapter 14: the engine writes its own tokens
        if r.after is None:
            coming.append((r.arrival, count, r))
            count += 1
        else:
            followers.setdefault(r.after, []).append(r)
    heapq.heapify(coming)
    begin = coming[0][0]

    def order(now: float, ready: float) -> None:
        out.replicas.append(Replica(f"engine-{len(out.replicas)}", model, engine, now, ready))

    for _ in range(scaler.least):
        order(begin, begin)
    look = begin + every
    while True:
        here = [r for r in out.replicas if r.gone is None]
        first = min(here, key=lambda r: r.next_time())
        at = min(first.next_time(), coming[0][0] if coming else float("inf"))
        if at == float("inf"):
            return out
        if look <= at:
            serving = [r for r in here if r.ready <= look and r.leaving is None]
            row = {s: sum(f(r, look - every, look) for r in serving) for s, f in SIGNALS.items()}
            staying = [r for r in here if r.leaving is None]
            n = scaler.want(look, len(staying), row[signal])
            for _ in range(n - len(staying)):
                order(look, look + start_seconds)
            for r in staying[n:]:  # the newest go, after they have finished what they have
                r.leaving = look
                if not r.open:
                    r.gone = look
            out.looks.append({"at": look, "ordered": n, "serving": len(serving), **row})
            look += every
            continue
        if coming and coming[0][0] <= at:
            now, _, r = heapq.heappop(coming)
            load = {p.name: p.open for p in here if p.ready <= now and p.leaving is None}
            name = pick(prefix_of(_head(r)), load)
            next(p for p in here if p.name == name).send(r, now)
            continue
        for seq in first.step():
            out.done.append(_done(seq))
            for f in followers.pop(seq.req.id, []):
                heapq.heappush(
                    coming, (first.clock + f.gap, count, replace(f, arrival=first.clock + f.gap))
                )
                count += 1
        if first.leaving is not None and not first.open:
            first.gone = first.clock


def _head(r: Request) -> list[int]:
    return [int(t) for t in r.prompt[:2048]]
