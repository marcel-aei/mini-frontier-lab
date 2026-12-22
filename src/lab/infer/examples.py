"""The measurements of chapter 14's lessons: the GPU runs ``ie-bench`` in
``data/fixtures/14/gpu`` (``scripts/inference_gpu.py``) and chapter 13's recorded tickets."""

from __future__ import annotations

import json
from functools import cache

import numpy as np

from lab.core.config import FIXTURES_DIR

GPU_DIR = FIXTURES_DIR / "14" / "gpu"
TICKET_SECONDS = 10.0  # the agent's objective (lab.serve.examples.OBJECTIVES)


@cache
def gpu(part: str, card: str = "h100") -> dict:
    """One measurement of the recorded ``ie-bench`` runs on ``card`` ("h100" or "l40s"): the
    newest run on that card that holds the part without an error."""
    for run in sorted(GPU_DIR.glob("ie-bench-*"), reverse=True):
        path = run / f"{part}.json"
        if (
            not path.exists()
            or card not in json.loads((run / "launch.json").read_text())["gpu"].lower()
        ):
            continue
        body = json.loads(path.read_text())
        if "error" not in body:
            return body
    raise FileNotFoundError(f"no ie-bench run on {card} holds {part} without an error")


def steps(fmt: str = "bf16", card: str = "h100") -> dict[tuple[int, int], float]:
    """Seconds between the tokens of a pure decode step, by (batch, context), as the client sees
    them (median)."""
    rows = gpu(f"speed-{fmt}", card)["rows"]
    return {(r["batch"], r["context"]): r["wall"] for r in rows if r["kind"] == "decode"}


def prefills(fmt: str = "bf16", card: str = "h100") -> dict[int, float]:
    """Seconds to the first token of one prompt on an idle engine, by its tokens (median)."""
    rows = gpu(f"speed-{fmt}", card)["rows"]
    return {r["tokens"]: r["ttft"] for r in rows if r["kind"] == "prefill"}


def ticket_times(fmt: str = "bf16", card: str = "h100") -> np.ndarray:
    """Seconds of model time of each recorded ticket, measured on the idle engine."""
    rows, total = gpu(f"speed-{fmt}", card)["tickets"], {}
    for task, start, end in zip(rows["task"], rows["admitted"], rows["finished"], strict=True):
        total[task] = total.get(task, 0.0) + end - start
    return np.array(list(total.values()))


@cache
def layer_errors() -> dict[str, dict[str, np.ndarray]]:
    """format -> {"weight", "output"}: the relative errors of the rounded layers."""
    rows, out = gpu("quantize")["layers"], {}
    for fmt, w, o in zip(rows["format"], rows["weight_error"], rows["output_error"], strict=True):
        out.setdefault(fmt, ([], []))[0].append(w)
        out[fmt][1].append(o)
    return {f: {"weight": np.array(w), "output": np.array(o)} for f, (w, o) in out.items()}


@cache
def ticket_shape() -> tuple[np.ndarray, np.ndarray]:
    """(turns, reply tokens) of the recorded one-ticket episodes."""
    from lab.serve import traffic

    convs = traffic.recorded()["agent"]
    return (np.array([len(c.turns) for c in convs]),
            np.array([sum(r for _, r in c.turns) for c in convs]))  # fmt: skip


def ticket_seconds(step: float, first: float) -> np.ndarray:
    """Seconds of model time each recorded ticket takes on an idle GPU (a calculation): every
    turn waits ``first`` seconds for its first token and ``step`` for each one after it."""
    turns, tokens = ticket_shape()
    return turns * first + (tokens - turns) * step


def step_needed(first: float, quantile: float = 0.99, bound: float = TICKET_SECONDS) -> float:
    """The longest step at which ``quantile`` of the recorded tickets stay within ``bound``."""
    turns, tokens = ticket_shape()
    each = np.sort((bound - turns * first) / (tokens - turns))[::-1]
    return float(each[int(np.ceil(quantile * len(each))) - 1])
