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
