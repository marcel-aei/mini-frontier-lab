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
        self.scheduler, self.model, self.decode_only = scheduler, model, decode_only
        self.coming: list[tuple[float, int, Request]] = []
        self.clock, self.busy_seconds, self.count = 0.0, 0.0, 0
        self.steps: list[Step] = []

    def send(self, request: Request, at: float) -> None:
        heapq.heappush(self.coming, (at, self.count, request))
        self.count += 1

    def next_time(self) -> float:
        """When this pool can start its next step; infinity if it has nothing to do."""
        if self.scheduler.busy:
            return self.clock
        return max(self.clock, self.coming[0][0]) if self.coming else float("inf")

    def step(self) -> list:
        """One step; returns the sequences that finished in it."""
        self.clock = self.next_time()
        while self.coming and self.coming[0][0] <= self.clock:
            at, _, request = heapq.heappop(self.coming)
            self.scheduler.submit(replace(request, arrival=at))
        works = self.scheduler.schedule(self.clock)
        if not works:
            raise ValueError("a request does not fit into this pool's empty cache")
        # a sequence that arrives here with its cache computes nothing in its first step
        priced = [w for w in works if w.n == 1] if self.decode_only else works
        seconds = self.model.seconds(shape_of(priced)) if priced else 0.0
        self.steps.append(Step(self.clock, seconds, shape_of(priced), self.scheduler.allocator.used,
                               len(self.scheduler.running), len(self.scheduler.waiting)))  # fmt: skip
        self.clock += seconds
        self.busy_seconds += seconds
        return self.scheduler.complete(works, [0] * len(works), self.clock)


def run_split(requests: Iterable[Request], model: StepTime, prefill: Scheduler, decode: Scheduler,
              transfer: Callable[[int], float]) -> tuple[Trace, Pool, Pool]:  # fmt: skip
    """Serve ``requests`` on two pools; ``transfer(tokens)``: seconds to move the cache of that
    many tokens. Returns every request's times, as chapter 13's ``run``, and the two pools."""
    first, second = Pool(prefill, model), Pool(decode, model, decode_only=True)
    followers: dict[str, list[Request]] = {}
    original: dict[str, Request] = {}
    begun: dict[str, tuple[float, float, float, int]] = {}  # arrival, admitted, first token, cached
    for r in requests:
        original[r.id] = r
        if r.after is None:
            first.send(replace(r, output_len=1), r.arrival)
        else:
            followers.setdefault(r.after, []).append(r)
    trace = Trace()

    def finish(r: Request, end: float) -> None:
        arrival, admitted, at, cached = begun[r.id]
        trace.done.append(Done(r.id, r.cls, r.task or r.id, arrival, admitted, at, end,
                               len(r.prompt), r.output_len, cached,
                               len(r.prompt) - cached + r.output_len, 0, r.deadline))  # fmt: skip
        for f in followers.pop(r.id, []):
            first.send(replace(f, output_len=1), end + f.gap)

    while min(first.next_time(), second.next_time()) < float("inf"):
        pool = first if first.next_time() <= second.next_time() else second
        for seq in pool.step():
            r = original[seq.req.id]
            if pool is second:
                finish(r, seq.finished_at)
                continue
            begun[r.id] = (seq.req.arrival, seq.admitted_at, seq.first_at, seq.cached_tokens)
            if r.output_len == 1:
                finish(r, seq.first_at)
                continue
            # the first token travels with the cache; the decode pool writes the rest
            reply = None if r.reply is None else r.reply[1 : r.output_len]
            token = 0 if r.reply is None else int(r.reply[0])
            moved = replace(r, prompt=np.append(r.prompt, token), reply=reply,
                            output_len=r.output_len - 1, after=None)  # fmt: skip
            second.send(moved, seq.first_at + transfer(len(r.prompt)))
    trace.steps = sorted(first.steps + second.steps, key=lambda s: s.at)
    trace.preemptions = prefill.preemptions + decode.preemptions
    return trace, first, second


# --- the customer's model on two GPUs (lesson 14.15) ------------------------------------------------

STATE_BYTES, KV_BYTES_PER_TOKEN = 19.76e6, 12.3e3  # one sequence of the customer's model (13.4)
LINK = 12.5e9  # bytes per second between two machines, 100 Gbit/s


def cache_seconds(tokens: int, link: float = LINK) -> float:
    """Seconds to move the cache of one sequence of the customer's model (a calculation)."""
    return (STATE_BYTES + KV_BYTES_PER_TOKEN * tokens) / link


def split_engine(requests: Iterable[Request], model, engine: dict) -> tuple[Trace, Pool, Pool]:
    """``run_split`` with a production engine's settings on both GPUs (``Engine.describe``),
    served in the order of arrival, the replies the engine's own (``lab.infer.steptime``)."""

    def scheduler(share: bool) -> Scheduler:
        blocks = BlockAllocator(engine["num_blocks"], engine["block_size"], share=share)
        budget = engine["max_batched_tokens"] if share else 10**9  # an arriving cache is no work
        return Scheduler(blocks, max_seqs=engine["max_seqs"], max_tokens=budget, chunk=share)

    plain = [replace(r, reply=None, priority=0) for r in requests]
    return run_split(plain, model, scheduler(True), scheduler(False), cache_seconds)


def halves(requests: Iterable[Request]) -> tuple[list[Request], list[Request]]:
    """The conversations dealt to two GPUs in turn, each with all of its requests, so that a
    follow-up finds its own history in the cache."""
    requests, side = list(requests), {}
    for r in requests:
        side.setdefault(r.task or r.id, len(side) % 2)
    return tuple([r for r in requests if side[r.task or r.id] == g] for g in (0, 1))
