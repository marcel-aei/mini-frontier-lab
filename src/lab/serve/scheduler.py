"""The scheduler: which sequences the next step of the model computes, and with which blocks.

One scheduler serves both the engine and the simulator. Each step it returns a list of
``Work`` items, one per sequence: the tokens of that sequence whose keys and values the step
computes. A sequence that is decoding needs one token; one that was just admitted needs its whole
prompt (prefill), less the blocks the prefix cache already holds. After the step every sequence
whose known tokens are all computed emits its next token.

Two policies:

* ``static``: a batch of up to ``max_seqs`` requests is admitted only when the previous batch
  has finished completely. A sequence that ends early leaves its place empty until the longest
  one is done.
* ``continuous``: the batch is formed anew at every step (iteration-level scheduling). A finished
  sequence leaves at once, and waiting requests join as soon as there is room: a place in the
  batch (``max_seqs``), tokens in the step's budget (``max_tokens``), and free blocks.

Memory is handed out by ``lab.serve.blocks.BlockAllocator``: block by block as a sequence grows
(``reserve=None``), or ``reserve`` tokens' worth at admission, as a contiguous allocation would.
When a growing sequence finds no free block, the scheduler preempts the sequence that came last
(lowest priority first): its blocks are released and it goes back to the queue, to be computed
again from its tokens when there is room (recomputation, not swapping).

The queue is ordered by priority, then arrival. Admission stops at the first request that does
not fit, so a long request is never overtaken forever by short ones behind it: no request
starves, at the price of head-of-line blocking.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence as Tokens
from dataclasses import dataclass, field

from lab.serve.blocks import BlockAllocator, chain


@dataclass(frozen=True)
class Request:
    """A request as it arrives: its prompt's tokens and how many tokens it generates.

    ``reply``, when given, holds the tokens the request generates: the engine still computes
    every step, but emits these tokens instead of its own, so that a recorded conversation is
    replayed exactly (the next turn's prompt then contains them, and the prefix cache can find
    them). ``priority``: lower is served first. ``deadline``: seconds after arrival, for classes
    whose target is a time to finish.

    The turns of an agent's task depend on each other: turn two cannot arrive before turn one
    has answered and its tool has run. ``after`` names the request this one follows, and
    ``gap`` the seconds between that request's last token and this one's arrival; ``arrival``
    is then ignored. ``task`` groups the requests of one task (default: the request itself).

    ``prompt`` and ``reply`` are any sequence of token ids: a tuple, or a NumPy view into a
    conversation that many requests share (the scheduler copies it when it admits the request),
    so that a day of traffic does not hold every prompt as Python integers."""

    id: str
    arrival: float
    prompt: Tokens[int]
    output_len: int
    cls: str = "default"
    priority: int = 0
    reply: Tokens[int] | None = None
    deadline: float | None = None
    task: str = ""
    after: str | None = None
    gap: float = 0.0

    def __post_init__(self) -> None:
        if len(self.prompt) == 0 or self.output_len < 1:
            raise ValueError(f"{self.id}: needs a prompt and at least one output token")
        if self.reply is not None and len(self.reply) < self.output_len:
            raise ValueError(f"{self.id}: reply shorter than output_len")


@dataclass(eq=False)
class Sequence:
    """A request inside the engine: its tokens so far and its blocks."""

    req: Request
    tokens: list[int]
    blocks: list[int] = field(default_factory=list)
    state: list[int] = field(default_factory=list)  # blocks holding a fixed state per sequence
    hashes: list[int] = field(default_factory=list)  # chain hashes of the registered full blocks
    computed: int = 0  # tokens whose keys and values are in the cache
    emitted: int = 0
    order: int = 0  # arrival order, ties broken by submission
    admitted_at: float | None = None
    first_at: float | None = None
    finished_at: float | None = None
    token_times: list[float] = field(default_factory=list)
    preempted: int = 0
    phase: str = "waiting"  # "waiting", "running" or "done"
    cached_tokens: int = 0  # prompt tokens found in the prefix cache at the first admission
    computed_tokens: int = 0  # tokens computed for this sequence, recomputation included

    @property
    def key(self) -> tuple[int, float, int]:
        return (self.req.priority, self.req.arrival, self.order)

    @property
    def done(self) -> bool:
        return self.emitted >= self.req.output_len


@dataclass(frozen=True)
class Work:
    """One sequence's part of a step: tokens ``start`` to ``start + n`` are computed."""

    seq: Sequence
    start: int
    n: int

    @property
    def emits(self) -> bool:
        return self.start + self.n == len(self.seq.tokens)


@dataclass
class Scheduler:
    allocator: BlockAllocator
    policy: str = "continuous"  # or "static"
    max_seqs: int = 256
    max_tokens: int = 8192  # tokens per step; a prefill longer than this runs alone
    chunk: bool = False  # split a prefill over several steps to keep within max_tokens
    reserve: int | None = None  # tokens reserved per sequence at admission; None: paged
    state_blocks: int = 0  # blocks of fixed state every sequence holds (linear attention)
    waiting: list[Sequence] = field(default_factory=list)
    running: list[Sequence] = field(default_factory=list)
    preemptions: int = 0
    _count: int = 0

    def __post_init__(self) -> None:
        if self.policy not in ("static", "continuous"):
            raise ValueError(f"unknown policy {self.policy}")

    @property
    def block_size(self) -> int:
        return self.allocator.block_size

    @property
    def busy(self) -> bool:
        return bool(self.waiting or self.running)

    def submit(self, req: Request) -> Sequence:
        seq = Sequence(req, _ids(req.prompt), order=self._count)
        self._count += 1
        self._enqueue(seq)
        return seq

    def _enqueue(self, seq: Sequence) -> None:
        bisect.insort(self.waiting, seq, key=lambda s: s.key)

    # --- blocks --------------------------------------------------------------------------------
    def _blocks_for(self, tokens: int) -> int:
        return math.ceil(tokens / self.block_size)

    def _grow(self, seq: Sequence, tokens: int) -> bool:
        """Give ``seq`` blocks for ``tokens`` slots; False if the allocator ran out."""
        while len(seq.blocks) < self._blocks_for(tokens):
            block = self.allocator.allocate()
            if block is None:
                return False
            seq.blocks.append(block)
        return True

    def _free(self, seq: Sequence) -> None:
        self.allocator.release(seq.blocks + seq.state)
        seq.blocks, seq.state, seq.hashes, seq.computed = [], [], [], 0

    def _preempt(self, seq: Sequence) -> None:
        self.running.remove(seq)
        seq.phase = "waiting"
        self._free(seq)
        seq.preempted += 1
        self.preemptions += 1
        self._enqueue(seq)

    # --- admission -----------------------------------------------------------------------------
    def _admit(self, seq: Sequence, now: float) -> bool:
        """Take blocks for ``seq``'s prompt (the cached prefix first); False if they do not fit,
        in which case nothing is held."""
        total = len(seq.tokens)
        # at least one token must be computed to get the logits of the next one
        matched = self.allocator.match(chain(seq.tokens[: total - 1], self.block_size))
        seq.blocks = list(matched)
        seq.hashes = chain(seq.tokens[: len(matched) * self.block_size], self.block_size)
        seq.computed = len(matched) * self.block_size
        need = max(total, self.reserve or 0)
        short = self._blocks_for(need) - len(seq.blocks) + self.state_blocks
        if short > self.allocator.available or not self._grow(seq, need):
            self._free(seq)
            return False
        seq.state = [self.allocator.allocate() for _ in range(self.state_blocks)]
        if seq.admitted_at is None:
            seq.admitted_at = now
            seq.cached_tokens = seq.computed
        return True

    # --- one step ------------------------------------------------------------------------------
    def schedule(self, now: float) -> list[Work]:
        """The work of the next step. Empty only if nothing is waiting or running.

        When a running sequence needs a block and none is free, the sequence that is last in
        queue order (lowest priority, latest arrival) is preempted. It is usually the one with
        the least work done, so recomputing it costs least, and preempting it never puts a
        later request ahead of an earlier one. Preempting the longest sequence instead would
        free the most blocks at once, but it throws away the most computed tokens, which come
        back as recomputation, and it hits the oldest requests, whose latency is already the
        largest: the tail grows."""
        works: list[Work] = []
        budget = self.max_tokens
        # 1. sequences already running (kept in queue order): the next token or prefill chunk
        for seq in list(self.running):
            if seq.phase != "running":  # preempted below for an earlier sequence
                continue
            need = len(seq.tokens) - seq.computed
            n = min(need, budget) if self.chunk else need
            if n <= 0 or (n > budget and works):
                continue
            while not self._grow(seq, seq.computed + n):
                victim = self.running[-1]  # the last in queue order
                self._preempt(victim)
                if victim is seq:
                    break
            if seq.phase == "running":
                works.append(Work(seq, seq.computed, n))
                budget -= n
        # 2. new sequences
        if self.policy == "static" and self.running:
            return works
        while self.waiting and len(self.running) < self.max_seqs:
            seq = self.waiting[0]
            if not self._admit(seq, now):
                break
            need = len(seq.tokens) - seq.computed
            n = min(need, budget) if self.chunk else need
            if self.policy == "continuous" and (n <= 0 or (n > budget and works)):
                self._free(seq)
                break
            self.waiting.pop(0)
            seq.phase = "running"
            bisect.insort(self.running, seq, key=lambda s: s.key)
            works.append(Work(seq, seq.computed, n))
            budget -= n
        return works

    def complete(self, works: list[Work], tokens: list[int], now: float) -> list[Sequence]:
        """Record a step that ended at ``now``: ``tokens[i]`` is the token ``works[i]`` emits
        (ignored for work that does not reach the end of its sequence). Returns the sequences
        that finished."""
        finished = []
        for work, token in zip(works, tokens, strict=True):
            seq = work.seq
            seq.computed = work.start + work.n
            seq.computed_tokens += work.n
            self._register(seq)
            if not work.emits:
                continue
            if seq.req.reply is not None:
                token = int(seq.req.reply[seq.emitted])
            seq.tokens.append(token)
            seq.emitted += 1
            seq.token_times.append(now)
            if seq.first_at is None:
                seq.first_at = now
            if seq.done:
                seq.finished_at = now
                seq.phase = "done"
                self.running.remove(seq)
                self.allocator.release(seq.blocks + seq.state)
                seq.blocks, seq.state = [], []
                finished.append(seq)
        return finished

    def _register(self, seq: Sequence) -> None:
        full = seq.computed // self.block_size
        if full > len(seq.hashes):
            start = len(seq.hashes)
            parent = seq.hashes[-1] if seq.hashes else 0
            new = chain(seq.tokens[start * self.block_size : full * self.block_size],
                        self.block_size, parent)  # fmt: skip
            for i, h in enumerate(new):
                self.allocator.register(seq.blocks[start + i], h)
            seq.hashes.extend(new)


def _ids(tokens) -> list[int]:
    """A request's tokens as a list of Python integers (NumPy arrays convert in one call)."""
    return tokens.tolist() if hasattr(tokens, "tolist") else list(tokens)
