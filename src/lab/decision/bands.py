"""Three bands on one probability: accept, revise, escalate.

A judge that says only pass or fail forces one threshold to do two jobs: keep wrong results from
going out, and keep people from checking right ones. Two thresholds split the work. Above
``accept`` a result goes out unchecked. Below ``escalate`` it goes to a person, because it is
probably wrong and a second machine attempt is not worth its price. In between it is revised:
the request runs again, here on the frontier model, and that result goes out.

The thresholds are the customer's decision, stated as two targets: at most ``max_error`` of the
accepted results may be wrong, and at most ``max_escalated_pass`` of the escalated ones may have
been right (people's time spent on work that was fine). ``choose`` finds the widest bands that
meet both targets on data the thresholds are fitted to; ``nested`` fits them, and the model, on
other tasks than the ones they are applied to, so the measured error of the accepted band is an
honest estimate of what the customer will see.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from lab.core.stats import share
from lab.decision.model import DecisionModel, cross_fit, folds_by_group

ACCEPT, REVISE, ESCALATE = "accept", "revise", "escalate"
BANDS = (ACCEPT, REVISE, ESCALATE)
GRID = np.round(np.linspace(0.0, 1.0, 101), 2)


@dataclass(frozen=True)
class Bands:
    accept: float  # p >= accept: accept
    escalate: float  # p < escalate: escalate

    def assign(self, p: Sequence[float]) -> np.ndarray:
        raise NotImplementedError


def choose(
    p: Sequence[float], y: Sequence[bool], max_error: float = 0.05, max_escalated_pass: float = 0.2
) -> Bands:
    """The lowest accept threshold whose accepted results are wrong at most ``max_error`` of the
    time, and the highest escalate threshold whose escalated results were right at most
    ``max_escalated_pass`` of the time (never above the accept threshold)."""
    raise NotImplementedError


def nested(
    rows: Sequence[Mapping[str, float]],
    y: Sequence[bool],
    groups: Sequence[str],
    names: Sequence[str],
    k: int = 8,
    l2: float = 1.0,
    seed: int = 0,
    **targets: float,
) -> tuple[np.ndarray, np.ndarray]:
    """(probability, band) per row, both from a model and thresholds fitted without its task.
    The thresholds of each outer fold are chosen on the out-of-fold predictions of the others."""
    raise NotImplementedError


def nested_thresholds(
    p: Sequence[float],
    y: Sequence[bool],
    groups: Sequence[str],
    k: int = 8,
    seed: int = 0,
    **targets: float,
) -> np.ndarray:
    """The band per row for a judge whose probabilities are given (the LLM judge): only the
    thresholds are fitted, on the other tasks."""
    raise NotImplementedError


def summary(band: Sequence[str], y: Sequence[bool]) -> dict[str, tuple[int, int, str]]:
    """Per band: (results in it, results the verifier passed, the pass share with interval)."""
    raise NotImplementedError


@dataclass(frozen=True)
class Pipeline:
    n: int
    shipped_wrong: int  # accepted or revised results that go out wrong
    revised: int
    escalated: int

    def __str__(self) -> str:
        raise NotImplementedError


def pipeline(band: Sequence[str], y: Sequence[bool], revised_y: Sequence[bool]) -> Pipeline:
    """What goes out: accepted results as they are, revised ones as the second attempt
    (``revised_y``) came out, escalated ones checked by a person and therefore right."""
    raise NotImplementedError


def nested_apply(
    train_rows: Sequence[Mapping[str, float]],
    y: Sequence[bool],
    train_groups: Sequence[str],
    test_rows: Sequence[Mapping[str, float]],
    test_groups: Sequence[str],
    names: Sequence[str],
    k: int = 8,
    l2: float = 1.0,
    seed: int = 0,
    **targets: float,
) -> tuple[np.ndarray, np.ndarray]:
    """``nested`` for other episodes of the same tasks: model and thresholds fitted on the
    training rows of other tasks, applied to the test rows."""
    raise NotImplementedError
