"""Timed steps of the engine at chosen shapes: the measurements a step-time model is fitted on.

``step_grid`` builds sequences of the wanted lengths directly in the pool (each with its own
blocks, filled with random tokens: the time of a step does not depend on what the tokens are),
and times one step for each shape: a decode of ``batch`` sequences at ``context`` tokens, a
prefill of ``tokens`` new tokens after ``start`` cached ones, or both in one step; with
``spread``, the decoders' lengths are spread evenly up to ``context``, so that they fall into
several of the engine's groups (``lab.serve.engine.decode_groups``).
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict

import torch

from lab.serve.engine import shape_of
from lab.serve.scheduler import Request, Sequence, Work


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def _seq(length: int, first_block: int, block_size: int, vocab: int, gen) -> Sequence:
    tokens = torch.randint(0, vocab, (length,), generator=gen).tolist()
    req = Request("bench", 0.0, tuple(tokens[:1]), 1)
    blocks = list(range(first_block, first_block + -(-length // block_size)))
    return Sequence(req, tokens, blocks=blocks)


def works_for(case: dict, block_size: int, vocab: int, gen) -> tuple[list[Work], int]:
    """The step of one case, and how many blocks its sequences use."""
    works, block = [], 0
    b = case.get("batch", 0)
    if case.get("spread"):  # lengths spread evenly up to the context: several groups
        contexts = [round(64 + (case["context"] - 64) * k / max(b - 1, 1)) for k in range(b)]
    else:
        contexts = [case.get("context", 0)] * b
    for context in contexts:  # decoding sequences: one new token each
        s = _seq(context + 1, block, block_size, vocab, gen)
        works.append(Work(s, context, 1))
        block += len(s.blocks)
    for _ in range(case.get("prefills", 0)):
        s = _seq(case["start"] + case["tokens"], block, block_size, vocab, gen)
        works.append(Work(s, case["start"], case["tokens"]))
        block += len(s.blocks)
    return works, block


def step_grid(paged, cases: list[dict], repeats: int = 5, warmup: int = 2) -> list[dict]:
    """Median seconds of a step for every case that fits into the pool."""
    gen = torch.Generator().manual_seed(0)
    capacity = paged.k.shape[1] // paged.block_size
    rows = []
    for case in cases:
        works, blocks = works_for(case, paged.block_size, paged.cfg.vocab, gen)
        row = {**case, "shape": asdict(shape_of(works))}
        if blocks > capacity:
            rows.append({**row, "skipped": f"needs {blocks} blocks of {capacity}"})
            continue
        times = []
        for i in range(warmup + repeats):
            _sync(paged.device)
            t0 = time.perf_counter()
            paged.step(works).argmax(-1).tolist()
            _sync(paged.device)
            if i >= warmup:
                times.append(time.perf_counter() - t0)
        rows.append({**row, "seconds": statistics.median(times), "times": times})
    return rows


def default_cases(tiny: bool = False) -> list[dict]:
    """Decodes at every batch and three contexts, prefills at every length with and without a
    cached prefix, and mixed steps (one prefill among decodes)."""
    if tiny:
        return ([{"batch": b, "context": c} for b in (1, 4) for c in (8, 32)]
                + [{"prefills": 1, "tokens": n, "start": s} for n in (8, 32) for s in (0, 16)]
                + [{"batch": 4, "context": 16, "prefills": 1, "tokens": 16, "start": 0}]
                + [{"batch": 6, "context": 600, "spread": True}])  # fmt: skip
    batches = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    return (
        [{"batch": b, "context": c} for c in (128, 1024, 4096) for b in batches]
        + [{"prefills": 1, "tokens": n, "start": s}
           for s in (0, 2048) for n in (16, 64, 256, 1024, 2048, 4096, 8192)]
        + [{"prefills": p, "tokens": 512, "start": 0} for p in (2, 4, 8)]
        + [{"batch": b, "context": 1024, "prefills": 1, "tokens": n, "start": 1024}
           for b in (8, 64, 256) for n in (256, 2048)]
        + [{"batch": b, "context": c, "spread": True} for c in (2048, 8192) for b in (8, 32, 128)]
        + [{"batch": b, "context": c} for c in (700, 3000, 6000) for b in (3, 24, 96)]
    )  # fmt: skip
