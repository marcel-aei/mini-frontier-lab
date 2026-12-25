"""The measurements of chapter 14's lessons: the GPU runs ``ie-bench`` in
``data/fixtures/14/gpu`` (``scripts/inference_gpu.py``) and chapter 13's recorded tickets."""

from __future__ import annotations

import json
from functools import cache
from math import comb

import numpy as np

from lab.core.config import FIXTURES_DIR

GPU_DIR = FIXTURES_DIR / "14" / "gpu"
TICKET_SECONDS = 10.0  # the agent's objective (lab.serve.examples.OBJECTIVES)


@cache
def gpu(part: str, card: str = "h100", run: str = "") -> dict:
    """One measurement of the recorded ``ie-bench`` runs on ``card`` ("h100" or "l40s"): the
    newest run on that card that holds the part without an error, among the runs whose name ends
    with ``run``."""
    for run in sorted(GPU_DIR.glob(f"ie-bench-*{run}"), reverse=True):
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


# --- the evaluations per format (lessons 14.8 and 14.9) --------------------------------------------

FIRST_EVAL = "150048"  # the run that evaluated bf16 before the one with every format


@cache
def episodes(fmt: str = "bf16", run: str = "") -> tuple[dict, ...]:
    """The episodes of one format on chapter 05's 64 tasks, 32 trials each."""
    return tuple(gpu(f"eval-{fmt}", run=run)["episodes"])


def trials(fmt: str = "bf16", run: str = "") -> dict[str, list[bool]]:
    """task -> its outcomes, the shape ``lab.evals.stats`` compares."""
    out: dict[str, list[bool]] = {}
    for e in episodes(fmt, run):
        out.setdefault(e["task"], []).append(bool(e["passed"]))
    return out


def pass_k(outcomes: dict[str, list[bool]], k: int) -> dict[str, list[float]]:
    """pass^k per task: the chance that ``k`` of its recorded trials, drawn without replacement,
    all passed. A list of one number per task, so that ``paired_bootstrap`` can compare it."""
    return {t: [comb(sum(o), k) / comb(len(o), k)] for t, o in outcomes.items()}


@cache
def judged(fmt: str = "bf16", run: str = "") -> tuple[list, np.ndarray, list[str], list]:
    """(router's features, verifier's outcomes, task ids, judge's features) per episode, what
    chapter 11's decision models read."""
    from lab.decision.features import Trace, after, before
    from lab.evals import examples as E

    tasks = {t.id: t for t in E.tasks()}
    rows = episodes(fmt, run)
    return ([before(tasks[e["task"]].prompt) for e in rows], np.array([e["passed"] for e in rows]),
            [e["task"] for e in rows], [after(Trace.of_row(e, tasks[e["task"]])) for e in rows])  # fmt: skip
