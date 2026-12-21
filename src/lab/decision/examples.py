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

from dataclasses import dataclass, replace
from functools import cache

import numpy as np

from lab.decision import calibration as K
from lab.decision.bands import nested, nested_thresholds
from lab.decision.features import AFTER, BEFORE, Trace, after, before
from lab.decision.model import cross_fit
from lab.evals import examples as E
from lab.evals.env import EnvTask
from lab.evals.judge import agreement

FRONTIER = "anthropic"
STAND_IN = "gemini"  # a frontier model in the role of the own model, for comparison
BETTER = "openai"  # stands in for a better own model in the break-even
FOLDS = 8
TARGETS = {"max_error": 0.05, "max_escalated_pass": 0.2}


@cache
def judge_table() -> tuple[list[dict[str, float]], np.ndarray, list[str], list[str]]:
    """(features, verifier labels, task ids, providers) for every recorded episode, in the order
    of ``lab.evals.examples.judged_runs`` (the order of the LLM judgments)."""
    raise NotImplementedError


def llm_probabilities(judge: str, mode: str = "evidence") -> np.ndarray:
    """``trace``: the judge read the calls and the final reply; ``evidence``: only the calls."""
    raise NotImplementedError


def logit(p: np.ndarray, eps: float = 0.005) -> np.ndarray:
    raise NotImplementedError


def judge_rows(judge: str | None = None) -> tuple[list[dict[str, float]], tuple[str, ...]]:
    """The decision model's input as judge: the trace features alone, or with the score of an
    LLM judge that read the same evidence (its log-odds as one more feature)."""
    raise NotImplementedError


def judge_probabilities(judge: str | None = None) -> np.ndarray:
    """The decision model as judge, every episode predicted by a model fitted on other tasks."""
    raise NotImplementedError


@dataclass(frozen=True)
class Scores:
    ece: tuple[float, float, float]  # estimate, low, high
    log_loss: float
    brier: float
    auc: float
    kappa: float  # agreement with the verifier at 0.5

    def __str__(self) -> str:
        raise NotImplementedError


def scores(p: np.ndarray, y: np.ndarray, groups) -> Scores:
    raise NotImplementedError


def judge_bands(judge: str | None = None, **targets: float) -> tuple[np.ndarray, np.ndarray]:
    raise NotImplementedError


def llm_bands(judge: str, mode: str = "evidence", **targets: float) -> np.ndarray:
    raise NotImplementedError


@cache
def _frontier() -> dict[tuple[str, int], tuple[bool, float]]:
    raise NotImplementedError


def revision() -> np.ndarray:
    """Per episode, whether a revision would come out right: the frontier model's run of the same
    task in the *other* trial, so that a frontier episode is never its own revision."""
    raise NotImplementedError


@dataclass(frozen=True)
class OwnRun:
    task: EnvTask
    trial: int
    passed: bool
    usd: float
    trace: Trace | None  # None where the run kept no calls


OPEN_STAGES = ("base", "distilled", "GRPO")  # chapter 10's open-weight model (lesson 10.12)


@cache
def own_runs(own: str = STAND_IN) -> tuple[OwnRun, ...]:
    """The runs of the model that plays the own model on chapter 05's 64 tasks: a recorded
    provider, or a stage of chapter 10's open-weight model. The open model's cost is a
    calculation (the GPU's price times its seconds per episode, lesson 10.14)."""
    raise NotImplementedError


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
    raise NotImplementedError


def judge_probabilities_own(own: str) -> np.ndarray:
    """The local judge (trace features only) fitted on the own model's episodes, each predicted
    without its task (cross-fitted)."""
    raise NotImplementedError


def router_probabilities(table: RouterTable) -> np.ndarray:
    raise NotImplementedError


# --- sensitivity --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Deployment:
    """Per task and trial of the own model: the router's decision, the judge's band of its
    result, and the frontier model's run of the same task and trial. Router and judge are fitted
    on chapter 05's episodes of *other* tasks, so they meet each task for the first time.

    The frontier fallback goes through chapter 06's gateway; its recorded runs without the
    gateway stand in for it, because the gateway changed no measurable share there
    (``gateway_change``)."""

    tasks: list[str]
    to_own: np.ndarray
    band: np.ndarray
    own_right: np.ndarray
    own_usd: np.ndarray
    frontier_right: np.ndarray
    frontier_usd: np.ndarray
    tickets: np.ndarray


ROUTE_THRESHOLD = 0.5


def gateway_change(model: str = "claude-haiku-5-5") -> tuple[float, float, float]:
    """Chapter 06's paired measurement: the frontier model's success with the gateway minus
    without it, on the same tasks and trials, with its 95 percent interval over tasks."""
    raise NotImplementedError


@cache
def deployment(own: str = STAND_IN, judge_on: str = "own") -> Deployment:
    """``judge_on``: the episodes the local judge (trace features only) is fitted on, the own
    model's (``"own"``, cross-fitted by task) or the frontier episodes of chapter 05
    (``"frontier"``), whose pass rate is not the own model's."""
    raise NotImplementedError


def sensitivity_curve(
    own: str = STAND_IN,
    shares=(0.0, 0.25, 0.5, 0.75, 1.0),
    seed: int = 0,
    oracle: bool = False,
    judge_on: str = "own",
):
    """``lab.decision.residency.simulate`` with a growing share of the tasks marked sensitive
    (drawn once, so each share contains the smaller ones). ``oracle`` replaces the judge's bands
    by the verifier's verdict, accepting what passed and handing on what failed: the bound for a
    local judge that is never wrong."""
    raise NotImplementedError
