"""The serving loop: requests arrive, the scheduler forms each step, an executor computes it.

``run`` is the same loop for the engine and the simulator; only the executor differs:

* ``ModelExecutor`` computes the step with a real model (``lab.serve.paged.PagedGPT``) and
  measures how long it took, synchronizing with the GPU;
* ``lab.serve.sim.ModelledExecutor`` computes nothing and returns the time a step-time model
  (``lab.serve.steptime``) predicts for the same step.

Time is the engine's clock, not the wall's: it advances by the seconds of each step, and jumps
to the next arrival when nothing is waiting or running. Requests that arrive during a step join
at the next one. So a run of the engine and a run of the simulator see the same arrivals and make
the same scheduling decisions; they differ only where the step times differ.
"""

from __future__ import annotations

import heapq
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field, replace

import torch

from lab.serve.scheduler import Request, Scheduler, Work
from lab.serve.scheduler import Sequence as Seq

Executor = Callable[[list[Work]], tuple[float, list[int]]]


@dataclass(frozen=True)
class StepShape:
    """What a step computes, the inputs of a step-time model."""

    prefill_tokens: int  # tokens of sequences that compute more than one token
    prefill_seqs: int
    prefill_pairs: int  # query-key pairs of the prefills' attention
    decode_seqs: int  # sequences that compute one token
    decode_context: int  # cached tokens the decoding sequences read
    # slots the decoders' attention reads, each group padded to its width and batch bucket
    # (``decode_groups``); 0 where it was not recorded
    decode_padded: int = 0
    decode_groups: int = 0  # gathers the decoders' attention takes, one per group

    @property
    def tokens(self) -> int:
        raise NotImplementedError


# The shapes the engine computes the decoders' attention in. A step whose shape is new can cost
# more than one the GPU has seen (lesson 13.13), and padding every decoder to the longest one
# reads slots nobody needs: so decoders are grouped by length, each group padded to a width from
# WIDTHS and a batch from BATCHES, and a group gathers at most GROUP_SLOTS slots.
WIDTHS = tuple(sorted({256 * round(1.5**k) for k in range(12)}))  # 256, 512, 768, 1280 ... 22016

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
GROUP_SLOTS = 2**18


def _up(n: int, steps: Sequence[int]) -> int:
    """The smallest step that holds ``n``; past the last, a multiple of the last."""
    raise NotImplementedError


def decode_groups(lengths: Sequence[int]) -> list[tuple[list[int], int, int]]:
    """The decoders with ``lengths`` (tokens to attend to) as groups: (indices, padded batch,
    padded width). Every decoder goes to the group of its width bucket; a bucket whose padded
    gather would exceed ``GROUP_SLOTS`` is split."""
    raise NotImplementedError


def decode_shape(lengths: Sequence[int]) -> StepShape:
    """The shape of a step that only decodes, with decoders that attend to ``lengths`` tokens."""
    raise NotImplementedError


def shape_of(works: Sequence[Work]) -> StepShape:
    raise NotImplementedError


@dataclass(frozen=True)
class Step:
    at: float  # clock at the start of the step
    seconds: float
    shape: StepShape
    blocks_used: int
    running: int
    waiting: int


@dataclass(frozen=True)
class Done:
    """A finished request, with every time measured on the engine's clock."""

    id: str
    cls: str
    task: str
    arrival: float
    admitted: float
    first: float
    finished: float
    prompt: int
    output: int
    cached: int  # prompt tokens found in the prefix cache
    computed: int  # tokens computed, recomputation after preemption included
    preempted: int
    deadline: float | None

    @property
    def ttft(self) -> float:
        raise NotImplementedError

    @property
    def tpot(self) -> float:
        """Mean time per output token after the first."""
        raise NotImplementedError

    @property
    def latency(self) -> float:
        raise NotImplementedError


def _done(seq: Seq) -> Done:
    raise NotImplementedError


@dataclass
class Trace:
    done: list[Done] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    rejected: list[str] = field(default_factory=list)  # requests that never fit into the cache
    preemptions: int = 0
    outputs: dict[str, list[int]] = field(default_factory=dict)  # emitted tokens, not stored
    truncated: bool = False  # stopped at max_steps

    @property
    def end(self) -> float:
        raise NotImplementedError

    def to_dict(self) -> dict:
        """Column by column, rounded to microseconds: a day of steps stays small."""

        raise NotImplementedError

    @classmethod
    def from_dict(cls, body: dict) -> Trace:
        raise NotImplementedError


def run(
    requests: Iterable[Request], scheduler: Scheduler, execute: Executor, max_steps: int = 0,
    keep_outputs: bool = True,
) -> Trace:  # fmt: skip
    """Serve ``requests`` in the order they arrive; return what happened to each. A request
    with ``after`` arrives ``gap`` seconds after the request it follows has finished.
    ``keep_outputs``: keep every request's emitted tokens in ``Trace.outputs``."""
    raise NotImplementedError


class ModelExecutor:
    """Computes each step with a ``PagedGPT`` and measures it. Greedy: the emitted token is the
    most likely one (or the request's scripted reply, which the scheduler substitutes)."""

    def __init__(self, paged, clock: Callable[[], float] = time.perf_counter):
        raise NotImplementedError

    def _sync(self) -> None:
        raise NotImplementedError

    def __call__(self, works: list[Work]) -> tuple[float, list[int]]:
        raise NotImplementedError
