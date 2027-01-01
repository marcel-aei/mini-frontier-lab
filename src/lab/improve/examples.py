"""The measurements of chapter 16's lessons, and chapter 14's 2,048 recorded episodes read ticket by
ticket: the customer's model as it is (bf16) on chapter 05's suite, 32 trials of each request."""

from __future__ import annotations

import json
import re
from functools import cache

import numpy as np

from lab.core.config import FIXTURES_DIR
from lab.evals import examples as E
from lab.evals.env import EnvTask
from lab.improve import tasks as T
from lab.infer import examples as X

SIZES = (3, 6, 10)  # tickets in a batch


@cache
def tickets() -> tuple[dict, ...]:
    """Every ticket of every recorded batch: its kind and case, its place, and how it ended."""
    tasks = {t.id: t for t in E.tasks()}
    return tuple(
        {"task": e["task"], "trial": e["trial"], "size": len(tasks[e["task"]].tickets), "place": i,
         "kind": t.kind, "case": t.case, "mode": e["modes"][t.ticket]}
        for e in X.episodes() for i, t in enumerate(tasks[e["task"]].tickets) if e["level"] > 1)  # fmt: skip


def batches(fmt: str = "bf16") -> dict[str, list[bool]]:
    """batch -> solved or not, one entry per trial."""
    return {t: v for t, v in X.trials(fmt).items() if "-L1-" not in t}


def size_of(task: str) -> int:
    return SIZES[int(task.split("-L")[1][0]) - 2]


def right_by_batch(size: int) -> dict[str, list[bool]]:
    """batch -> right or not, one entry per ticket and trial: what ``cluster_bootstrap`` takes."""
    out: dict[str, list[bool]] = {}
    for t in tickets():
        if t["size"] == size:
            out.setdefault(t["task"], []).append(t["mode"] == "ok")
    return out


def same_mix(size: int) -> float:
    """The share of tickets handled right at one batch size, if every size had the same cases:
    the share of each case, weighted by how often the case occurs in all batches."""
    weight: dict[str, int] = {}
    hits: dict[str, list[bool]] = {}
    for t in tickets():
        weight[t["case"]] = weight.get(t["case"], 0) + 1
        if t["size"] == size:
            hits.setdefault(t["case"], []).append(t["mode"] == "ok")
    return sum(weight[c] * np.mean(h) for c, h in hits.items()) / sum(weight[c] for c in hits)


def parts_of_variance(trials: dict[str, list[bool]]) -> tuple[float, float]:
    """(between, within): how much of the scatter of an outcome comes from which request it is,
    and how much from trying the same request again."""
    n = len(next(iter(trials.values())))
    shares = np.array([np.mean(v) for v in trials.values()])
    within = float(np.mean(shares * (1 - shares)) * n / (n - 1))
    return float(shares.var(ddof=1)) - within / n, within


CLAIMS = {  # how a report says that the action of a workflow was taken
    "rma": r"\b(issued|created|approved)\b.{0,40}RMA",
    "escalation": r"\bescalated\b",
    "visit": r"\b(booked|escalated)\b",
}


def missing_actions() -> dict[str, int]:
    """The tickets whose needed action is missing, in the batches recorded with every call and with
    the report (the first two trials of each): how many the model opened, how many got a note, and
    in how many the report says that the action was taken."""
    tasks = {t.id: t for t in E.tasks()}
    out = {"missing": 0, "opened": 0, "noted": 0, "claimed": 0}
    for e in X.episodes():
        if e["level"] == 1 or e["trial"] >= 2:
            continue
        for t in tasks[e["task"]].tickets:
            if e["modes"][t.ticket] != "no action":
                continue
            calls = {name for name, args, *_ in e["calls"] if args.get("ticket") == t.ticket}
            line = " ".join(s for s in e["reply"].split("\n") if t.ticket in s)
            denied = re.search(r"\b(not|no|already)\b", line, re.I)
            out["missing"] += 1
            out["opened"] += "get_ticket" in calls
            out["noted"] += "add_note" in calls
            out["claimed"] += bool(re.search(CLAIMS[t.kind], line, re.I)) and not denied
    return out


@cache
def gpu(part: str) -> dict:
    """One part of this chapter's recorded GPU runs: from the newest run that holds it."""
    for folder in sorted((FIXTURES_DIR / "16" / "gpu").glob("si-*"), reverse=True):
        path = folder / f"{part}.json"
        if path.exists() and "error" not in (body := json.loads(path.read_text())):
            return body
    raise FileNotFoundError(f"no recorded run holds {part} without an error")


@cache
def request(task: str) -> EnvTask:
    """A development batch by its name."""
    return {t.id: t for t in T.dev()}[task]


def probe(name: str, size: int = 0, shared: bool | None = None) -> dict[str, list[bool]]:
    """batch -> solved or not in the run ``si-probe``, for ``name`` whole, split or journal; only
    batches of ``size`` tickets, or only those with (without) two tickets about the same unit."""
    out: dict[str, list[bool]] = {}
    for e in gpu(f"probe-{name}")["episodes"]:
        tickets = request(e["task"]).tickets
        if size and len(tickets) != size:
            continue
        if shared is not None and any(t.twin for t in tickets) != shared:
            continue
        out.setdefault(e["task"], []).append(bool(e["passed"]))
    return out
