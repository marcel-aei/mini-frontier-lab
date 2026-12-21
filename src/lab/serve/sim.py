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
        self.model = model

    def __call__(self, works: list[Work]) -> tuple[float, list[int]]:
        return self.model.seconds(shape_of(works)), [0] * len(works)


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
    alloc = BlockAllocator(num_blocks, block_size, share=share)
    return run(requests, Scheduler(alloc, **scheduler), ModelledExecutor(model), keep_outputs=False)
