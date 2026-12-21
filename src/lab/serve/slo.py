"""Service level objectives per class of request, and goodput: the load that meets them.

A latency target is a percentile and a bound: "99 percent of the staff's questions see their
first token within one second". It is stated per class, because the classes wait for different
things:

* a person reading a streamed answer waits for the first token (TTFT) and then for each next one
  (TPOT, the time per output token after the first);
* an agent working a ticket waits for whole turns, and the ticket for all of them: its target
  is the model's time for the ticket, the sum of its turns' latencies, without the time the
  agent's tools take between turns (the same time lesson 13.2 measured on the API);
* a batch has a deadline, a time by which it must be done, and no latency to speak of.

``check`` evaluates a run (``lab.serve.engine.Trace``) against the objectives: each class's
percentiles and the share of its requests (or tickets) inside the bound, with its n and 95
percent interval. Goodput is the rate of requests that meet their class's objective; throughput
counts the others too, and is the number a GPU's datasheet invites one to quote.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from lab.core.stats import wilson
from lab.serve.engine import Done


@dataclass(frozen=True)
class Objective:
    """Bounds that a share ``quantile`` of a class's requests must keep (None: no bound)."""

    ttft: float | None = None  # seconds to the first token
    tpot: float | None = None  # seconds per output token after the first
    task: float | None = None  # seconds of a task's requests, arrival to last token, summed
    deadline: bool = False  # the request's own deadline (``Request.deadline``) must hold
    quantile: float = 0.99

    def met(self, d: Done) -> bool:
        """Whether one request keeps its own bounds (``task`` is judged per task)."""
        if self.ttft is not None and d.ttft > self.ttft:
            return False
        if self.tpot is not None and d.output > 1 and d.tpot > self.tpot:
            return False
        return not (self.deadline and d.deadline is not None and d.latency > d.deadline)


def tasks(done: Iterable[Done]) -> dict[str, float]:
    """The model's seconds for every task: its requests' latencies summed, so the time a tool
    takes between two turns does not count against the GPU."""
    seconds: dict[str, float] = defaultdict(float)
    for d in done:
        seconds[d.task] += d.latency
    return dict(seconds)


@dataclass(frozen=True)
class ClassReport:
    cls: str
    n: int  # requests, or tasks where the objective is per task
    met: int
    p50: dict[str, float]
    p99: dict[str, float]

    @property
    def share(self) -> float:
        return self.met / self.n if self.n else float("nan")

    @property
    def interval(self) -> tuple[float, float]:
        return wilson(self.met, self.n)

    def holds(self, quantile: float) -> bool:
        """The objective holds if the share inside the bound reaches the quantile."""
        return self.n > 0 and self.share >= quantile


def check(done: Iterable[Done], objectives: Mapping[str, Objective]) -> dict[str, ClassReport]:
    by: dict[str, list[Done]] = defaultdict(list)
    for d in done:
        by[d.cls].append(d)
    out = {}
    for cls, ds in by.items():
        obj = objectives.get(cls, Objective())
        series = {"ttft": [d.ttft for d in ds], "tpot": [d.tpot for d in ds if d.output > 1],
                  "latency": [d.latency for d in ds]}  # fmt: skip
        if obj.task is not None:
            durations = tasks(ds)
            ok_req = defaultdict(lambda: True)
            for d in ds:
                ok_req[d.task] &= obj.met(d)
            series["task"] = list(durations.values())
            n, met = len(durations), sum(ok_req[t] and s <= obj.task for t, s in durations.items())
        else:
            n, met = len(ds), sum(obj.met(d) for d in ds)
        pct = {k: np.percentile(v, [50, 99]) for k, v in series.items() if v}
        out[cls] = ClassReport(cls, n, met, {k: float(v[0]) for k, v in pct.items()},
                               {k: float(v[1]) for k, v in pct.items()})  # fmt: skip
    return out


def goodput(done: Iterable[Done], objectives: Mapping[str, Objective], seconds: float) -> float:
    """Requests per second that met their class's objective (per request, task bounds aside)."""
    done = list(done)
    return sum(objectives.get(d.cls, Objective()).met(d) for d in done) / seconds
