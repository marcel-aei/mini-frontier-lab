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


class Replay:
    """Hands out recorded step times in order: run with it, the scheduler makes exactly the
    decisions it made when the steps took those times."""

    def __init__(self, seconds: Iterable[float]):
        self.seconds = iter(seconds)

    def __call__(self, works: list[Work]) -> tuple[float, list[int]]:
        return next(self.seconds), [0] * len(works)


def replay(requests: Iterable[Request], seconds: list[float], num_blocks: int, block_size: int = 16,
           share: bool = False, **scheduler) -> Trace:  # fmt: skip
    """The engine's run again, its measured step times in place of a model: the same steps in
    the same order (the scheduler depends only on the clock), now with every step's shape as
    this code computes it."""
    alloc = BlockAllocator(num_blocks, block_size, share=share)
    return run(requests, Scheduler(alloc, **scheduler), Replay(seconds), max_steps=len(seconds),
               keep_outputs=False)  # fmt: skip


def summary(
    trace: Trace, objectives, window: tuple[float, float], bin_seconds: float = 60.0
) -> dict:
    """What a lesson needs from one run, small enough to record: each class's report
    (``lab.serve.slo.check``), the work done, and the batch, cache and queue per bin of
    ``bin_seconds`` over ``window`` (seconds from midnight)."""
    from lab.serve import slo

    start, end = window
    nbins = max(1, round((end - start) / bin_seconds))
    bins = [
        {"steps": 0, "busy": 0.0, "running": 0, "blocks": 0, "waiting": 0} for _ in range(nbins)
    ]
    for s in trace.steps:
        i = int((s.at - start) // bin_seconds)
        if 0 <= i < nbins:
            b = bins[i]
            b["steps"] += 1
            b["busy"] += s.seconds
            b["running"] = max(b["running"], s.running)
            b["blocks"] = max(b["blocks"], s.blocks_used)
            b["waiting"] = max(b["waiting"], s.waiting)
    reports = {c: {"n": r.n, "met": r.met, "p50": r.p50, "p99": r.p99}
               for c, r in slo.check(trace.done, objectives).items()}  # fmt: skip
    latency: dict[str, list[float]] = {}
    for d in trace.done:
        latency.setdefault(d.cls, []).append(d.latency)
    steps = trace.steps
    return {
        "reports": reports,
        "mean_latency": {c: sum(v) / len(v) for c, v in latency.items()},
        "requests": len(trace.done),
        "rejected": len(trace.rejected),
        "preemptions": trace.preemptions,
        "steps": len(steps),
        "busy": sum(s.seconds for s in steps),
        "end": max((d.finished for d in trace.done), default=start),
        "prefill_tokens": sum(s.shape.prefill_tokens for s in steps),
        "decode_tokens": sum(s.shape.decode_seqs for s in steps),
        "cached_tokens": sum(d.cached for d in trace.done),
        "prompt_tokens": sum(d.prompt for d in trace.done),
        "max_running": max((s.running for s in steps), default=0),
        "max_blocks": max((s.blocks_used for s in steps), default=0),
        "bin_seconds": bin_seconds,
        "bins": {k: [round(b[k], 4) for b in bins] for k in bins[0]},
    }
