"""The customer's model in a production engine, driven and measured like the engine of chapter 13.

The engine is vLLM, as an example: it runs the model with a paged cache, continuous batching,
fused kernels and recorded command graphs, the parts of chapters 12 and 13 in one program. What
the lessons need from it does not depend on which engine it is:

* ``Config`` names one configuration: the checkpoint and its number format, the token budget of a
  step, how many sequences run at once, a draft for speculative decoding;
* ``Engine.serve`` plays the customer's requests (``lab.serve.scheduler.Request``) in real time
  and returns ``lab.serve.engine.Done`` rows, so ``lab.serve.slo.check`` judges both engines the
  same way;
* every iteration of the engine is recorded with what it computed and its seconds on the GPU,
  the inputs of ``lab.serve.steptime``.

``vllm`` is imported on first use. It lives in an environment of its own on the GPU machine
(``scripts/gpu/vllm-requirements.txt``), because it pins another PyTorch than the lab's.
"""

from __future__ import annotations

import asyncio
import os
import statistics
import time
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field

from lab.serve.engine import Done
from lab.serve.scheduler import Request

FLUSH = 3  # prompt tokens of the request that pushes the last iterations out (``Engine.flush``)


@dataclass(frozen=True)
class Config:
    name: str
    model: str  # a directory (``lab.infer.checkpoint.derive``) or a Hub id
    quantization: str = ""  # a format the engine rounds to as it loads, "fp8_per_tensor"
    eager: bool = False  # True: launch every kernel from Python, without recorded graphs
    max_batched_tokens: int = 8192  # new tokens a step may compute, prompt chunks included
    max_seqs: int = 256
    max_len: int = 16_384
    prefix_cache: bool = True
    draft: dict = field(default_factory=dict)  # {"method": "ngram" | "mtp", ...}
    memory: float = 0.85  # share of the GPU's memory the engine may take

    def engine_args(self) -> dict:
        raise NotImplementedError


@dataclass
class Records:
    """What the engine reports about its iterations, collected as columns of plain numbers."""

    iterations: list[dict] = field(default_factory=list)
    drafts: dict = field(default_factory=lambda: {"drafts": 0, "proposed": 0, "accepted": 0, "per_position": []})  # fmt: skip
    preempted: int = 0

    def record(self, stats) -> None:
        raise NotImplementedError


def columns(rows: Sequence[dict]) -> dict:
    raise NotImplementedError


class Engine:
    """The production engine in this process: its scheduler and its model run in processes that
    it starts, so that the measuring program does not slow its steps down."""

    def __init__(self, config: Config, **overrides):
        # a fresh process for the model: a forked one inherits this process's use of CUDA, even
        # a mere torch.cuda.is_available(), and then cannot start it (the engine notices only some
        # of these cases itself)
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    async def generate(self, prompt: Sequence[int], max_tokens: int, *, ignore_eos: bool = False,
                       temperature: float = 0.0, top_k: int = 0, seed: int | None = None) -> dict:  # fmt: skip
        """One request: its tokens and the wall-clock times at which they arrived."""
        raise NotImplementedError

    async def serve(self, requests: Sequence[Request], origin: float | None = None,
                    limit: int = 0) -> list[Done]:  # fmt: skip
        """Play ``requests`` in real time: each is sent at its arrival, a follower ``gap`` seconds
        after the request before it has finished. Every request generates as many tokens as the
        recorded one did, its own tokens (the engine cannot be told what to write), so a
        follower's prompt finds the prompt before it in the prefix cache, but not the reply.
        ``origin``: the clock at the start (default: the first arrival). ``limit``: how many
        tasks may be open at once, 0 for as many as arrive."""
        raise NotImplementedError

    # --- probes: one kind of step at a time -----------------------------------------------------

    async def warm_up(self) -> None:
        """Every kind of step once, so that no kernel is compiled during a measurement: prompts
        of more than one cache block, alone and together, new and from the cache, greedy and
        sampled."""
        raise NotImplementedError

    async def decode_probe(self, batch: int, context: int, tokens: int = 64, seed: int = 0) -> dict:
        """``batch`` sequences of ``context`` prompt tokens decode ``tokens`` tokens together: the
        median seconds of the steps in which all of them decode and none is prefilled, on the GPU
        (``gpu``) and between the tokens that arrive here (``wall``)."""
        # the last prompt is admitted several steps after the first: decode long enough to overlap
        raise NotImplementedError

    async def prefill_probe(self, tokens: int, repeats: int = 5, seed: int = 0) -> dict:
        """One prompt of ``tokens`` tokens on an idle engine: seconds to its first token, and
        the seconds of its steps on the GPU."""
        raise NotImplementedError

    async def flush(self) -> None:
        """The engine reports an iteration with a later one: a short request pushes the last
        ones out. Its own steps are in the record too, one prefill of ``FLUSH`` tokens and three
        decodes of one sequence."""
        raise NotImplementedError

    def take(self) -> tuple[list[dict], dict, int]:
        """The iterations, draft counts and preemptions since the last call."""
        raise NotImplementedError

    def describe(self) -> dict:
        raise NotImplementedError


def random_ids(n: int, seed: int) -> list[int]:
    raise NotImplementedError
