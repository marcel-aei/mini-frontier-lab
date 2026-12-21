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
        return self.prefill_tokens + self.decode_seqs


# The shapes the engine computes the decoders' attention in. A step whose shape is new can cost
# more than one the GPU has seen (lesson 13.13), and padding every decoder to the longest one
# reads slots nobody needs: so decoders are grouped by length, each group padded to a width from
# WIDTHS and a batch from BATCHES, and a group gathers at most GROUP_SLOTS slots.
WIDTHS = tuple(sorted({256 * round(1.5**k) for k in range(12)}))  # 256, 512, 768, 1280 ... 22016

BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
GROUP_SLOTS = 2**18


def _up(n: int, steps: Sequence[int]) -> int:
    """The smallest step that holds ``n``; past the last, a multiple of the last."""
    for s in steps:
        if n <= s:
            return s
    return -(-n // steps[-1]) * steps[-1]


def decode_groups(lengths: Sequence[int]) -> list[tuple[list[int], int, int]]:
    """The decoders with ``lengths`` (tokens to attend to) as groups: (indices, padded batch,
    padded width). Every decoder goes to the group of its width bucket; a bucket whose padded
    gather would exceed ``GROUP_SLOTS`` is split."""
    by_width: dict[int, list[int]] = {}
    for i in sorted(range(len(lengths)), key=lengths.__getitem__):
        by_width.setdefault(_up(lengths[i], WIDTHS), []).append(i)
    groups = []
    for width, members in sorted(by_width.items()):
        size = max(1, GROUP_SLOTS // width)
        size = max([b for b in BATCHES if b <= size], default=1)
        for k in range(0, len(members), size):
            part = members[k : k + size]
            groups.append((part, _up(len(part), BATCHES), width))
    return groups


def decode_shape(lengths: Sequence[int]) -> StepShape:
    """The shape of a step that only decodes, with decoders that attend to ``lengths`` tokens."""
    groups = decode_groups(lengths)
    padded = sum(b * w for _, b, w in groups)
    return StepShape(0, 0, 0, len(lengths), sum(lengths), padded, len(groups))


def shape_of(works: Sequence[Work]) -> StepShape:
    pre = [w for w in works if w.n > 1]
    dec = [w for w in works if w.n == 1]
    groups = decode_groups([w.start + 1 for w in dec])
    return StepShape(
        prefill_tokens=sum(w.n for w in pre),
        prefill_seqs=len(pre),
        prefill_pairs=sum(w.n * w.start + w.n * (w.n + 1) // 2 for w in pre),
        decode_seqs=len(dec),
        decode_context=sum(w.start + 1 for w in dec),
        decode_padded=sum(b * width for _, b, width in groups),
        decode_groups=len(groups),
    )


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
        return self.first - self.arrival

    @property
    def tpot(self) -> float:
        """Mean time per output token after the first."""
        return (self.finished - self.first) / max(self.output - 1, 1)

    @property
    def latency(self) -> float:
        return self.finished - self.arrival


def _done(seq: Seq) -> Done:
    r = seq.req
    return Done(r.id, r.cls, r.task or r.id, r.arrival, seq.admitted_at, seq.first_at, seq.finished_at,
                len(r.prompt), seq.emitted, seq.cached_tokens, seq.computed_tokens,
                seq.preempted, r.deadline)  # fmt: skip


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
        return max((d.finished for d in self.done), default=0.0)

    def to_dict(self) -> dict:
        """Column by column, rounded to microseconds: a day of steps stays small."""

        def cols(rows):
            if not rows:
                return {}
            keys = rows[0].keys()
            return {k: [round(r[k], 6) if isinstance(r[k], float) else r[k] for r in rows]
                    for k in keys}  # fmt: skip

        steps = [{**{k: v for k, v in asdict(s).items() if k != "shape"}, **asdict(s.shape)}
                 for s in self.steps]  # fmt: skip
        return {"done": cols([asdict(d) for d in self.done]), "steps": cols(steps),
                "rejected": self.rejected, "preemptions": self.preemptions,
                "truncated": self.truncated}  # fmt: skip

    @classmethod
    def from_dict(cls, body: dict) -> Trace:
        def rows(c):
            return [dict(zip(c, vals, strict=True)) for vals in zip(*c.values(), strict=True)]

        shape_keys = StepShape.__dataclass_fields__.keys()
        steps = []
        for r in rows(body["steps"]):
            shape = StepShape(**{k: r.pop(k) for k in shape_keys if k in r})
            steps.append(Step(**r, shape=shape))
        done = [Done(**r) for r in rows(body["done"])]
        return cls(
            done,
            steps,
            body["rejected"],
            body["preemptions"],
            truncated=body.get("truncated", False),
        )


def run(
    requests: Iterable[Request], scheduler: Scheduler, execute: Executor, max_steps: int = 0,
    keep_outputs: bool = True,
) -> Trace:  # fmt: skip
    """Serve ``requests`` in the order they arrive; return what happened to each. A request
    with ``after`` arrives ``gap`` seconds after the request it follows has finished.
    ``keep_outputs``: keep every request's emitted tokens in ``Trace.outputs``."""
    pending: list[tuple[float, int, Request]] = []
    followers: dict[str, list[Request]] = {}
    for n, r in enumerate(requests):
        if r.after is None:
            heapq.heappush(pending, (r.arrival, n, r))
        else:
            followers.setdefault(r.after, []).append(r)
    trace, clock, n = Trace(), 0.0, len(pending) + sum(map(len, followers.values()))
    while pending or scheduler.busy:
        while pending and pending[0][0] <= clock:
            scheduler.submit(heapq.heappop(pending)[2])
        if not scheduler.busy:
            clock = pending[0][0]
            continue
        if max_steps and len(trace.steps) >= max_steps:
            trace.truncated = True
            break
        works = scheduler.schedule(clock)
        if not works:  # the request at the head does not fit even into an empty cache
            trace.rejected.append(scheduler.waiting.pop(0).req.id)
            continue
        seconds, tokens = execute(works)
        alloc = scheduler.allocator
        trace.steps.append(Step(clock, seconds, shape_of(works), alloc.used,
                                len(scheduler.running), len(scheduler.waiting)))  # fmt: skip
        clock += seconds
        for seq in scheduler.complete(works, tokens, clock):
            trace.done.append(_done(seq))
            if keep_outputs:
                trace.outputs[seq.req.id] = seq.tokens[len(seq.req.prompt) :]
            for f in followers.pop(seq.req.id, []):
                heapq.heappush(pending, (clock + f.gap, n, replace(f, arrival=clock + f.gap)))
                n += 1
    trace.preemptions = scheduler.preemptions
    return trace


class ModelExecutor:
    """Computes each step with a ``PagedGPT`` and measures it. Greedy: the emitted token is the
    most likely one (or the request's scripted reply, which the scheduler substitutes)."""

    def __init__(self, paged, clock: Callable[[], float] = time.perf_counter):
        self.paged, self.clock = paged, clock

    def _sync(self) -> None:
        if self.paged.device.type == "cuda":
            torch.cuda.synchronize()

    def __call__(self, works: list[Work]) -> tuple[float, list[int]]:
        self._sync()
        t0 = self.clock()
        logits = self.paged.step(works)
        tokens = logits.argmax(-1).tolist()
        self._sync()
        return self.clock() - t0, tokens
