"""How long a step of the production engine takes: chapter 13's step-time model with one change.

Chapter 13's model charges a step a fixed time and adds the work it does. The production engine
has two kinds of step. A step that only decodes replays one recorded command graph, and its time
grows with the sequences and their context, as before. A step that reads a prompt has a shape of
its own and a floor that hardly depends on the prompt's length: up to ``GRAPH_TOKENS`` tokens the
engine replays the graph in pieces, beyond them it launches every kernel itself, which takes about
twice as long.

``fit`` takes the numbers from the measured grid (``speed-*``) alone, so that the runs under load
(``load-*``) stay a test (lesson 14.14). ``simulate`` serves a load part's requests with it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from lab.serve.engine import StepShape, Trace
from lab.serve.steptime import StepTime
from lab.serve.steptime import fit as fit_linear

GRAPH_TOKENS = 512  # the largest step the engine records graphs for, its default


@dataclass(frozen=True)
class EngineStepTime:
    """Seconds of a step; the interface of ``lab.serve.steptime.StepTime``."""

    decode: StepTime
    read: float  # a step that reads up to ``GRAPH_TOKENS`` tokens, whatever their number
    read_long: float  # a step that reads more than that
    read_token: float  # added per token beyond ``GRAPH_TOKENS``
    name: str = ""

    def seconds(self, shape: StepShape) -> float:
        if not shape.prefill_tokens:
            return self.decode.seconds(shape)
        beyond = max(0, shape.prefill_tokens - GRAPH_TOKENS)
        read = self.read_long + self.read_token * beyond if beyond else self.read
        return read + self.decode.seconds(shape) - self.decode.fixed


def fit(steps: dict[tuple[int, int], float], prefills: dict[int, float],
        name: str = "") -> EngineStepTime:  # fmt: skip
    """``steps``: (batch, context) -> seconds between tokens; ``prefills``: tokens -> seconds to
    the first token on an idle engine (``lab.infer.examples``)."""
    shapes = [StepShape(0, 0, 0, b, b * c) for b, c in steps]
    decode = fit_linear(shapes, list(steps.values()), name=name)
    read = float(np.median([t for n, t in prefills.items() if n <= GRAPH_TOKENS]))
    long = [(n - GRAPH_TOKENS, t) for n, t in prefills.items() if n > GRAPH_TOKENS]
    slope, floor = np.polyfit(*zip(*long, strict=True), 1)
    return EngineStepTime(decode, read, float(floor), max(0.0, float(slope)), name)


def simulate(requests, model, engine: dict, **scheduler) -> Trace:
    """Chapter 13's simulator with an engine's settings (``Engine.describe``, recorded with every
    part). The engine writes tokens of its own, so a follow-up finds the prompt before it in the
    cache and not the reply: the scripted replies are left out here too. It serves in the order of
    arrival, without the classes' priorities."""
    from lab.serve import sim

    settings = {"max_seqs": engine["max_seqs"], "max_tokens": engine["max_batched_tokens"],
                "chunk": True, "share": engine["prefix_cache"], **scheduler}  # fmt: skip
    return sim.simulate([replace(r, reply=None, priority=0) for r in requests], model, engine["num_blocks"],
                        engine["block_size"], **settings)  # fmt: skip
