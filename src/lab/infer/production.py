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
        args = {
            "model": self.model, "dtype": "bfloat16", "max_model_len": self.max_len,
            "max_num_seqs": self.max_seqs, "max_num_batched_tokens": self.max_batched_tokens,
            "enable_prefix_caching": self.prefix_cache, "enforce_eager": self.eager,
            "gpu_memory_utilization": self.memory, "language_model_only": True,
            "enable_logging_iteration_details": True, "seed": 0,
        }  # fmt: skip
        if self.quantization:
            args["quantization"] = self.quantization
        if self.draft:
            args["speculative_config"] = dict(self.draft)
        return args


@dataclass
class Records:
    """What the engine reports about its iterations, collected as columns of plain numbers."""

    iterations: list[dict] = field(default_factory=list)
    drafts: dict = field(default_factory=lambda: {"drafts": 0, "proposed": 0, "accepted": 0, "per_position": []})  # fmt: skip
    preempted: int = 0

    def record(self, stats) -> None:
        if stats is None:
            return
        now = time.perf_counter()
        self.preempted += stats.num_preempted_reqs
        for r in stats.iteration_records:
            if r.is_dummy:
                continue
            w = r.scheduled_workload
            self.iterations.append({
                "at": round(now, 5),  # when it was reported, on this process's clock
                "prefill_seqs": r.num_ctx_requests, "prefill_tokens": r.num_ctx_tokens,
                "decode_seqs": r.num_generation_requests, "decode_tokens": r.num_generation_tokens,
                "prefill_context": getattr(w, "sum_prefill_kv_tokens", 0) if w else 0,
                "decode_context": getattr(w, "sum_decode_kv_tokens", 0) if w else 0,
                "seconds": None if r.elapsed_ms is None else round(r.elapsed_ms / 1e3, 6),
                "running": stats.num_running_reqs, "waiting": stats.num_waiting_reqs,
            })  # fmt: skip
        s = stats.spec_decoding_stats
        if s is not None:
            d = self.drafts
            d["drafts"] += s.num_drafts
            d["proposed"] += s.num_draft_tokens
            d["accepted"] += s.num_accepted_tokens
            per = d["per_position"]
            per += [0] * (len(s.num_accepted_tokens_per_pos) - len(per))
            for i, n in enumerate(s.num_accepted_tokens_per_pos):
                per[i] += n


def columns(rows: Sequence[dict]) -> dict:
    return {k: [r[k] for r in rows] for k in rows[0]} if rows else {}


class Engine:
    """The production engine in this process: its scheduler and its model run in processes that
    it starts, so that the measuring program does not slow its steps down."""

    def __init__(self, config: Config, **overrides):
        # a fresh process for the model: a forked one inherits this process's use of CUDA, even
        # a mere torch.cuda.is_available(), and then cannot start it (the engine notices only some
        # of these cases itself)
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        from vllm import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM
        from vllm.v1.metrics.loggers import StatLoggerBase

        self.config, self.records = config, Records()
        outer = self

        class Collect(StatLoggerBase):
            def __init__(self, vllm_config, engine_index=0):
                pass

            def record(self, scheduler_stats, iteration_stats, mm_cache_stats=None, engine_idx=0):
                outer.records.record(scheduler_stats)

            def log_engine_initialized(self):
                pass

        args = AsyncEngineArgs(**{**config.engine_args(), **overrides})
        t0 = time.time()
        self.llm = AsyncLLM.from_engine_args(args, stat_loggers=[Collect])
        self.start_seconds = time.time() - t0
        self.offset = 0.0
        cache = self.llm.vllm_config.cache_config
        self.cache = {"block_size": cache.block_size, "num_blocks": cache.num_gpu_blocks}

    def close(self) -> None:
        self.llm.shutdown()

    async def generate(self, prompt: Sequence[int], max_tokens: int, *, ignore_eos: bool = False,
                       temperature: float = 0.0, top_k: int = 0, seed: int | None = None,
                       logprobs: bool = False) -> dict:  # fmt: skip
        """One request: its tokens and the wall-clock times at which they arrived. ``logprobs``: also
        the log-probability the model gave each token it chose, before temperature and top-k."""
        from vllm import SamplingParams, TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(max_tokens=max_tokens, ignore_eos=ignore_eos, seed=seed,
                                temperature=temperature, top_k=top_k, detokenize=False, logprobs=0 if logprobs else None,
                                output_kind=RequestOutputKind.DELTA)  # fmt: skip
        tokens: list[int] = []
        chosen: list[float] = []
        sent, first, cached = time.perf_counter(), None, 0
        prompt_ids = [int(t) for t in prompt]
        async for out in self.llm.generate(TokensPrompt(prompt_token_ids=prompt_ids), params,
                                           request_id=uuid.uuid4().hex):  # fmt: skip
            new = out.outputs[0].token_ids
            if new and first is None:
                first = time.perf_counter()
                cached = out.num_cached_tokens or 0
            tokens += new
            if logprobs:
                rows = out.outputs[0].logprobs
                chosen += [row[t].logprob for t, row in zip(new, rows, strict=True)]
        end = time.perf_counter()
        return {"tokens": tokens, "sent": sent, "first": first or end, "end": end,
                "cached": cached, "prompt": len(prompt_ids), "logprobs": chosen}  # fmt: skip

    async def load(self, model: str) -> None:
        """Replace the weights in place by those of another directory with the same tensors; what
        the prefix cache holds was computed with the old ones and is dropped."""
        await self.llm.collective_rpc("reload_weights", kwargs={"weights_path": str(model)})
        await self.llm.reset_prefix_cache()

    async def serve(self, requests: Sequence[Request], origin: float | None = None,
                    limit: int = 0) -> list[Done]:  # fmt: skip
        """Play ``requests`` in real time: each is sent at its arrival, a follower ``gap`` seconds
        after the request before it has finished. Every request generates as many tokens as the
        recorded one did, its own tokens (the engine cannot be told what to write), so a
        follower's prompt finds the prompt before it in the prefix cache, but not the reply.
        ``origin``: the clock at the start (default: the first arrival). ``limit``: how many
        tasks may be open at once, 0 for as many as arrive."""
        roots = [r for r in requests if r.after is None]
        after: dict[str, list[Request]] = {}
        for r in requests:
            if r.after is not None:
                after.setdefault(r.after, []).append(r)
        origin = min((r.arrival for r in roots), default=0.0) if origin is None else origin
        start, done = time.perf_counter() + 0.05, []
        self.offset = origin - start  # what brings the record's clock onto the requests' one
        gate = asyncio.Semaphore(limit or 10**9)

        async def one(r: Request, arrival: float) -> None:
            await asyncio.sleep(max(0.0, start + arrival - origin - time.perf_counter()))
            got = await self.generate(r.prompt, r.output_len, ignore_eos=True)
            t = {k: got[k] - start + origin for k in ("sent", "first", "end")}
            done.append(Done(r.id, r.cls, r.task or r.id, t["sent"], t["sent"], t["first"],
                             t["end"], got["prompt"], len(got["tokens"]), got["cached"],
                             got["prompt"] - got["cached"] + len(got["tokens"]), 0, r.deadline))  # fmt: skip
            for f in after.get(r.id, []):
                await one(f, t["end"] + f.gap)

        async def root(r: Request) -> None:
            async with gate:
                await one(r, r.arrival if not limit else 0.0)

        await asyncio.gather(*(root(r) for r in roots))
        return done

    # --- probes: one kind of step at a time -----------------------------------------------------

    async def warm_up(self) -> None:
        """Every kind of step once, so that no kernel is compiled during a measurement: prompts
        of more than one cache block, alone and together, new and from the cache, greedy and
        sampled."""
        for count in (1, 4):
            for temperature in (0.0, 0.7, 0.7):  # the last round finds its prompts in the cache
                await asyncio.gather(*(
                    self.generate(random_ids(1500, 9_000_000 + 10 * count + i), 32, ignore_eos=True,
                                  temperature=temperature, top_k=50 if temperature else 0, seed=i)
                    for i in range(count)))  # fmt: skip

    async def decode_probe(self, batch: int, context: int, tokens: int = 64, seed: int = 0) -> dict:
        """``batch`` sequences of ``context`` prompt tokens decode ``tokens`` tokens together: the
        median seconds of the steps in which all of them decode and none is prefilled, on the GPU
        (``gpu``) and between the tokens that arrive here (``wall``)."""
        # the last prompt is admitted several steps after the first: decode long enough to overlap
        waves = -(-batch * context // self.config.max_batched_tokens)
        n = tokens + 2 * waves
        before = len(self.records.iterations)
        got = await asyncio.gather(*(
            self.generate(random_ids(context, seed * 1000 + i), n, ignore_eos=True)
            for i in range(batch)))  # fmt: skip
        await self.flush()
        steps = [s for s in self.records.iterations[before:]
                 if s["prefill_seqs"] == 0 and s["decode_seqs"] == batch]  # fmt: skip
        gpu = [s["seconds"] for s in steps if s["seconds"] is not None]
        begin, end = max(g["first"] for g in got), min(g["end"] for g in got)
        gaps = [b["at"] - a["at"] for a, b in zip(steps, steps[1:], strict=False)
                if begin <= a["at"] and b["at"] <= end]  # fmt: skip
        return {"kind": "decode", "batch": batch, "context": context, "tokens": n,
                "steps": len(steps), "gpu": statistics.median(gpu) if gpu else None,
                "wall": statistics.median(gaps) if gaps else None,
                "tpot": statistics.median((g["end"] - g["first"]) / (n - 1) for g in got)}  # fmt: skip

    async def prefill_probe(self, tokens: int, repeats: int = 5, seed: int = 0) -> dict:
        """One prompt of ``tokens`` tokens on an idle engine: seconds to its first token, and
        the seconds of its steps on the GPU."""
        ttft, gpu = [], []
        for i in range(repeats):
            await self.flush()
            before = len(self.records.iterations)
            got = await self.generate(random_ids(tokens, 7_000_000 + seed + i), 2, ignore_eos=True)
            await self.flush()
            ttft.append(got["first"] - got["sent"])
            steps = [s["seconds"] for s in self.records.iterations[before:]
                     if s["prefill_tokens"] > FLUSH and s["seconds"] is not None]  # fmt: skip
            gpu.append(sum(steps) if steps else None)
        known = [g for g in gpu if g is not None]
        return {"kind": "prefill", "tokens": tokens, "ttft": statistics.median(ttft),
                "gpu": statistics.median(known) if known else None}  # fmt: skip

    async def flush(self) -> None:
        """The engine reports an iteration with a later one: a short request pushes the last
        ones out. Its own steps are in the record too, one prefill of ``FLUSH`` tokens and three
        decodes of one sequence."""
        await self.generate(list(range(11, 11 + FLUSH)), 4, ignore_eos=True)
        await asyncio.sleep(0.02)

    def take(self) -> tuple[list[dict], dict, int]:
        """The iterations, draft counts and preemptions since the last call."""
        r, self.records = self.records, Records()
        return r.iterations, r.drafts, r.preempted

    def describe(self) -> dict:
        return {**asdict(self.config), **self.cache, "start_seconds": round(self.start_seconds, 1)}


def random_ids(n: int, seed: int) -> list[int]:
    import random

    rng = random.Random(seed)
    return [rng.randrange(1000, 100_000) for _ in range(n)]
