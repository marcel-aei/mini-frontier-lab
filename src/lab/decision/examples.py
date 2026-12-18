"""Chapter 11's measurements of the decision model, on chapter 05's recorded episodes.

The data are the 384 episodes of the environment (three providers, 64 tasks, two trials), each
with the verifier's verdict as label, and the judgments the three LLM judges of chapter 05 gave
the same episodes. Nothing here calls a model: everything replays chapter 05's cassettes.

What the measurements show (each with its interval in ``scripts/measure_chapter11.py``): the
trace features alone give calibrated probabilities that rank poorly; an LLM judge ranks well
and is badly calibrated; the decision model with the LLM judge's score as one feature does
both. The LLM judges read the evidence only (``evidence``), never the agent's final reply, so a
reply that claims success cannot move any of them.

| Function | What it measures |
|---|---|
| ``llm_probabilities`` | the LLM judges of chapter 05, from the trace or from the evidence alone |
| ``judge_probabilities`` | the decision model as judge, alone or with an LLM judge's score |
| ``scores`` | ECE with interval, log loss, Brier, AUC and kappa of one judge |
| ``judge_bands`` | the three bands of the decision model, thresholds fitted on other tasks |
| ``llm_bands`` | the same for an LLM judge |
| ``revision`` | what a revision would return: the frontier model's other trial of the task |
| ``router_table`` | the router: own model vs frontier per task and trial, with the costs |

Until chapter 10's own model is evaluated on the suite, the router's "own model" is a stand-in:
the cheapest recorded model (``STAND_IN``). The functions take the provider as an argument, so
the own model's episodes replace the stand-in without a change here.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from lab.decision import calibration as K
from lab.decision.bands import nested, nested_thresholds
from lab.decision.features import AFTER, BEFORE, Trace, after, before
from lab.decision.model import cross_fit
from lab.evals import examples as E
from lab.evals.judge import agreement

FRONTIER = "anthropic"
STAND_IN = "gemini"  # stands in for the own model until chapter 10's evaluation is recorded
FOLDS = 8
TARGETS = {"max_error": 0.05, "max_escalated_pass": 0.2}


@cache
def judge_table() -> tuple[list[dict[str, float]], np.ndarray, list[str], list[str]]:
    """(features, verifier labels, task ids, providers) for every recorded episode, in the order
    of ``lab.evals.examples.judged_runs`` (the order of the LLM judgments)."""
    runs = E.judged_runs()
    rows = [after(Trace.of(r)) for _, r in runs]
    y = np.array([r.passed for _, r in runs])
    return rows, y, [r.task.id for _, r in runs], [p for p, _ in runs]


def llm_probabilities(judge: str, mode: str = "evidence") -> np.ndarray:
    """``trace``: the judge read the calls and the final reply; ``evidence``: only the calls."""
    found = E.judgments(judge) if mode == "trace" else E.evidence_judgments(judge)
    return np.array([j.p_correct for j in found])


def logit(p: np.ndarray, eps: float = 0.005) -> np.ndarray:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)  # judges say 0 and 100; keep them finite
    return np.log(p / (1 - p))


def judge_rows(judge: str | None = None) -> tuple[list[dict[str, float]], tuple[str, ...]]:
    """The decision model's input as judge: the trace features alone, or with the score of an
    LLM judge that read the same evidence (its log-odds as one more feature)."""
    rows = judge_table()[0]
    if judge is None:
        return rows, AFTER
    scores = logit(llm_probabilities(judge, "evidence"))
    return [{**r, "llm_judge": float(v)} for r, v in zip(rows, scores, strict=True)], (
        *AFTER,
        "llm_judge",
    )


def judge_probabilities(judge: str | None = None) -> np.ndarray:
    """The decision model as judge, every episode predicted by a model fitted on other tasks."""
    rows, names = judge_rows(judge)
    _, y, groups, _ = judge_table()
    return cross_fit(rows, y, groups, names, FOLDS)


@dataclass(frozen=True)
class Scores:
    ece: tuple[float, float, float]  # estimate, low, high
    log_loss: float
    brier: float
    auc: float
    kappa: float  # agreement with the verifier at 0.5

    def __str__(self) -> str:
        e, lo, hi = self.ece
        return (f"ECE {e:.3f} ({lo:.3f}-{hi:.3f}), log loss {self.log_loss:.3f}, "
                f"Brier {self.brier:.3f}, AUC {self.auc:.3f}, kappa {self.kappa:.2f}")  # fmt: skip


def scores(p: np.ndarray, y: np.ndarray, groups) -> Scores:
    return Scores(
        K.ece_interval(p, y, groups),
        K.log_loss(p, y),
        K.brier(p, y),
        K.auc(p, y),
        agreement(list(y), list(p >= 0.5)).kappa,
    )


def judge_bands(judge: str | None = None, **targets: float) -> tuple[np.ndarray, np.ndarray]:
    rows, names = judge_rows(judge)
    _, y, groups, _ = judge_table()
    return nested(rows, y, groups, names, FOLDS, **{**TARGETS, **targets})


def llm_bands(judge: str, mode: str = "evidence", **targets: float) -> np.ndarray:
    _, y, groups, _ = judge_table()
    return nested_thresholds(llm_probabilities(judge, mode), y, groups, FOLDS,
                             **{**TARGETS, **targets})  # fmt: skip


@cache
def _frontier() -> dict[tuple[str, int], tuple[bool, float]]:
    n = len(E.tasks())
    return {(r.task.id, i // n): (r.passed, r.cost_usd) for i, r in enumerate(E.env_runs(FRONTIER))}


def revision() -> np.ndarray:
    """Per episode, whether a revision would come out right: the frontier model's run of the same
    task in the *other* trial, so that a frontier episode is never its own revision."""
    n = len(E.tasks())
    out = []
    for p in E.PROVIDERS:
        for i, r in enumerate(E.env_runs(p)):
            out.append(_frontier()[(r.task.id, 1 - i // n)][0])
    return np.array(out)


@dataclass(frozen=True)
class RouterTable:
    rows: list[dict[str, float]]
    tasks: list[str]
    own_right: np.ndarray
    api_right: np.ndarray
    own_usd: np.ndarray
    api_usd: np.ndarray


def router_table(own: str = STAND_IN) -> RouterTable:
    """One row per task and trial of the own model, paired with the frontier's same trial."""
    n = len(E.tasks())
    runs = list(enumerate(E.env_runs(own)))
    pair = [_frontier()[(r.task.id, i // n)] for i, r in runs]
    return RouterTable(
        [before(r.task.prompt) for _, r in runs],
        [r.task.id for _, r in runs],
        np.array([r.passed for _, r in runs]),
        np.array([a for a, _ in pair]),
        np.array([r.cost_usd for _, r in runs]),
        np.array([c for _, c in pair]),
    )


def router_probabilities(table: RouterTable) -> np.ndarray:
    return cross_fit(table.rows, table.own_right, table.tasks, BEFORE, FOLDS)


# --- residency: the deployed suite of chapter 06, with and without the gateway -------------------


@dataclass(frozen=True)
class Deployment:
    """Chapter 06's suite on the signed rules, per task and trial, in the same order: the own
    model's run, the frontier model's run plainly and through the gateway, and the router's and
    the judge's view of the own model's run. Router and judge are fitted on chapter 05's
    episodes of *other* tasks, so they meet each task of the suite for the first time."""

    p_route: np.ndarray
    p_judge: np.ndarray
    band: np.ndarray
    own_right: np.ndarray
    own_usd: np.ndarray
    frontier_right: np.ndarray
    frontier_usd: np.ndarray
    masked_right: np.ndarray
    masked_usd: np.ndarray
    tickets: np.ndarray


@cache
def deployment(own: str = STAND_IN) -> Deployment:
    from lab.decision.bands import nested_apply
    from lab.decision.model import cross_apply
    from lab.gateway import examples as G
    from lab.handover import examples as H

    own_runs = H.suite_runs(H.SMALL[own])
    plain = H.suite_runs(H.SMALL[FRONTIER])
    masked = G.gateway_runs(H.SMALL[FRONTIER]).runs
    assert (
        [r.task.id for r in own_runs] == [r.task.id for r in plain] == [r.task.id for r in masked]
    )
    groups = [r.task.id for r in own_runs]

    t = router_table(own)  # chapter 05: the own model's outcomes, as the router's training data
    p_route = cross_apply(t.rows, t.own_right, t.tasks, [before(r.task.prompt) for r in own_runs],
                          groups, BEFORE, FOLDS)  # fmt: skip
    rows, y, judged, _ = judge_table()
    p_judge, band = nested_apply(rows, y, judged, [after(Trace.of(r)) for r in own_runs], groups,
                                 AFTER, FOLDS, **TARGETS)  # fmt: skip
    arr = lambda runs, f: np.array([f(r) for r in runs])  # noqa: E731
    return Deployment(
        p_route, p_judge, band,
        arr(own_runs, lambda r: r.passed), arr(own_runs, lambda r: r.cost_usd),
        arr(plain, lambda r: r.passed), arr(plain, lambda r: r.cost_usd),
        arr(masked, lambda r: r.passed), arr(masked, lambda r: r.cost_usd),
        arr(own_runs, lambda r: len(r.task.tickets)),
    )  # fmt: skip


ROUTE_THRESHOLD = 0.5


def residency(
    channel: str = "tickets",
    own: str = STAND_IN,
    threshold: float = ROUTE_THRESHOLD,
    human_usd_per_ticket: float | None = None,
):
    """Every level of ``lab.decision.residency`` on the deployed suite."""
    from lab.decision.residency import LEVELS, simulate

    d = deployment(own)
    extra = {} if human_usd_per_ticket is None else {"human_usd_per_ticket": human_usd_per_ticket}
    return [
        simulate(
            level,
            channel,
            d.p_route >= threshold,
            d.band,
            d.own_right,
            d.own_usd,
            d.frontier_right,
            d.frontier_usd,
            d.masked_right,
            d.masked_usd,
            d.tickets,
            **extra,
        )  # fmt: skip
        for level in LEVELS
    ]


def residency_curve(channel: str = "tickets", own: str = STAND_IN, thresholds=None):
    """``residency`` for every router threshold: per level, the trade between people, errors and
    cost as more of the traffic is kept away from the own model."""
    if thresholds is None:
        thresholds = [*np.round(np.linspace(0, 1, 11), 1), 1.01]
    return {float(t): residency(channel, own, float(t)) for t in thresholds}
