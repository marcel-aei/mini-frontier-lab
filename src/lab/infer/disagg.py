"""Prefill and decode on separate GPUs, simulated with chapter 13's scheduler and step times.

A long prefill in a step delays every sequence that decodes in it. Two remedies exist. Chunked
prefill splits the prompt over several steps, so no step grows long (``Scheduler.chunk``).
Separate pools take the prefill off the decoders' GPU altogether: one GPU reads the prompt and
writes the first token, the cache travels to another, which only decodes.

``run_split`` serves requests on such a pair. Both pools are the scheduler of chapter 13, each
with its own clock and blocks. A request enters the prefill pool as a prompt with one output
token; when that is written, its cache takes ``transfer`` seconds to the decode pool, where the
request arrives as a sequence whose prompt is already computed: its admission costs no time.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Iterable
from dataclasses import replace

import numpy as np

from lab.serve.blocks import BlockAllocator
from lab.serve.engine import Done, Step, Trace, shape_of
from lab.serve.scheduler import Request, Scheduler
from lab.serve.steptime import StepTime


class Pool:
    """One GPU of the pair: a scheduler, a clock, and the requests on their way to it."""

    def __init__(self, scheduler: Scheduler, model: StepTime, decode_only: bool = False):
        raise NotImplementedError

    def send(self, request: Request, at: float) -> None:
        raise NotImplementedError

    def next_time(self) -> float:
        """When this pool can start its next step; infinity if it has nothing to do."""
        raise NotImplementedError

    def step(self) -> list:
        """One step; returns the sequences that finished in it."""
        raise NotImplementedError


def run_split(requests: Iterable[Request], model: StepTime, prefill: Scheduler, decode: Scheduler,
              transfer: Callable[[int], float]) -> tuple[Trace, Pool, Pool]:  # fmt: skip
    """Serve ``requests`` on two pools; ``transfer(tokens)``: seconds to move the cache of that
    many tokens. Returns every request's times, as chapter 13's ``run``, and the two pools."""
    raise NotImplementedError


# --- the customer's model on two GPUs (lesson 14.15) ------------------------------------------------

STATE_BYTES, KV_BYTES_PER_TOKEN = 19.76e6, 12.3e3  # one sequence of the customer's model (13.4)
LINK = 12.5e9  # bytes per second between two machines, 100 Gbit/s


def cache_seconds(tokens: int, link: float = LINK) -> float:
    """Seconds to move the cache of one sequence of the customer's model (a calculation)."""
    raise NotImplementedError


def split_engine(requests: Iterable[Request], model, engine: dict) -> tuple[Trace, Pool, Pool]:
    """``run_split`` with a production engine's settings on both GPUs (``Engine.describe``),
    served in the order of arrival, the replies the engine's own (``lab.infer.steptime``)."""

    raise NotImplementedError


def halves(requests: Iterable[Request]) -> tuple[list[Request], list[Request]]:
    """The conversations dealt to two GPUs in turn, each with all of its requests, so that a
    follow-up finds its own history in the cache."""
    raise NotImplementedError
