"""The simulator: the engine's loop and scheduler, with a step-time model in place of the GPU.

A run of the engine on a day of the customer's traffic needs the GPU for a day. The simulator
replays the same day in seconds of CPU time: it schedules exactly as the engine does
(``lab.serve.engine.run`` with the same ``Scheduler``), and asks a ``StepTime`` model how long
each step would have taken. Queueing, batching, preemption and the prefix cache are therefore
not modelled but executed; the only approximation is the step time.

That makes the simulator's error measurable on its own: run the engine on a load, fit the
step-time model on other steps, simulate the same load, and compare throughput and percentiles
(lesson 13.12). Where it holds, the simulator answers the questions the engine is too slow or too
expensive for: how many requests a GPU serves at the SLO, which batch limit, which priorities.
"""

from __future__ import annotations

from collections.abc import Iterable

from lab.serve.blocks import BlockAllocator
from lab.serve.engine import Trace, Work, run, shape_of
from lab.serve.scheduler import Request, Scheduler
from lab.serve.steptime import StepTime


class ModelledExecutor:
    """Returns the modelled seconds of a step and the requests' scripted tokens (or zeros)."""

    def __init__(self, model: StepTime):
        raise NotImplementedError

    def __call__(self, works: list[Work]) -> tuple[float, list[int]]:
        raise NotImplementedError


def simulate(
    requests: Iterable[Request],
    model: StepTime,
    num_blocks: int,
    block_size: int = 16,
    share: bool = False,
    **scheduler,
) -> Trace:
    """One run of the scheduler (``lab.serve.scheduler.Scheduler`` keyword arguments) over
    ``requests`` with modelled step times."""
    raise NotImplementedError


class Replay:
    """Hands out recorded step times in order: run with it, the scheduler makes exactly the
    decisions it made when the steps took those times."""

    def __init__(self, seconds: Iterable[float]):
        raise NotImplementedError

    def __call__(self, works: list[Work]) -> tuple[float, list[int]]:
        raise NotImplementedError


def replay(requests: Iterable[Request], seconds: list[float], num_blocks: int, block_size: int = 16,
           share: bool = False, **scheduler) -> Trace:  # fmt: skip
    """The engine's run again, its measured step times in place of a model: the same steps in
    the same order (the scheduler depends only on the clock), now with every step's shape as
    this code computes it."""
    raise NotImplementedError


def summary(
    trace: Trace, objectives, window: tuple[float, float], bin_seconds: float = 60.0
) -> dict:
    """What a lesson needs from one run, small enough to record: each class's report
    (``lab.serve.slo.check``), the work done, and the batch, cache and queue per bin of
    ``bin_seconds`` over ``window`` (seconds from midnight)."""
    raise NotImplementedError
