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
        p = np.asarray(p, float)
        return np.where(p >= self.accept, ACCEPT, np.where(p < self.escalate, ESCALATE, REVISE))


def choose(
    p: Sequence[float], y: Sequence[bool], max_error: float = 0.05, max_escalated_pass: float = 0.2
) -> Bands:
    """The lowest accept threshold whose accepted results are wrong at most ``max_error`` of the
    time, and the highest escalate threshold whose escalated results were right at most
    ``max_escalated_pass`` of the time (never above the accept threshold)."""
    p, y = np.asarray(p, float), np.asarray(y, bool)
    accept = 1.01  # accept nothing if no threshold meets the target
    for t in GRID:
        m = p >= t
        if m.any() and 1 - y[m].mean() <= max_error:
            accept = float(t)
            break
    escalate = 0.0
    for t in GRID[::-1]:
        m = p < t
        if t <= accept and m.any() and y[m].mean() <= max_escalated_pass:
            escalate = float(t)
            break
    return Bands(accept, escalate)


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
    y, groups = np.asarray(y, bool), np.asarray(groups)
    fold = folds_by_group(list(groups), k, seed)
    p = np.empty(len(rows))
    band = np.empty(len(rows), dtype=object)
    for f in range(k):
        test = fold == f
        if not test.any():
            continue
        train_rows = [r for r, t in zip(rows, test, strict=True) if not t]
        inner = cross_fit(train_rows, y[~test], list(groups[~test]), names, k - 1, l2, seed)
        bands = choose(inner, y[~test], **targets)
        model = DecisionModel(names, l2).fit(train_rows, y[~test])
        p[test] = model.predict([r for r, t in zip(rows, test, strict=True) if t])
        band[test] = bands.assign(p[test])
    return p, band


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
    p, y = np.asarray(p, float), np.asarray(y, bool)
    fold = folds_by_group(list(groups), k, seed)
    band = np.empty(len(p), dtype=object)
    for f in range(k):
        test = fold == f
        if test.any():
            band[test] = choose(p[~test], y[~test], **targets).assign(p[test])
    return band


def summary(band: Sequence[str], y: Sequence[bool]) -> dict[str, tuple[int, int, str]]:
    """Per band: (results in it, results the verifier passed, the pass share with interval)."""
    band, y = np.asarray(band), np.asarray(y, bool)
    out = {}
    for b in BANDS:
        m = band == b
        n, k = int(m.sum()), int(y[m].sum())
        out[b] = (n, k, share(k, n) if n else "-")
    return out


@dataclass(frozen=True)
class Pipeline:
    n: int
    shipped_wrong: int  # accepted or revised results that go out wrong
    revised: int
    escalated: int

    def __str__(self) -> str:
        return (f"wrong out {share(self.shipped_wrong, self.n)}, revised "
                f"{share(self.revised, self.n)}, to a person {share(self.escalated, self.n)}")  # fmt: skip


def pipeline(band: Sequence[str], y: Sequence[bool], revised_y: Sequence[bool]) -> Pipeline:
    """What goes out: accepted results as they are, revised ones as the second attempt
    (``revised_y``) came out, escalated ones checked by a person and therefore right."""
    band, y, r = np.asarray(band), np.asarray(y, bool), np.asarray(revised_y, bool)
    wrong = ((band == ACCEPT) & ~y) | ((band == REVISE) & ~r)
    return Pipeline(len(y), int(wrong.sum()), int((band == REVISE).sum()),
                    int((band == ESCALATE).sum()))  # fmt: skip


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
    y, train_groups = np.asarray(y, bool), np.asarray(train_groups)
    names_all = sorted(set(train_groups) | set(test_groups))
    fold_of = dict(zip(names_all, folds_by_group(names_all, k, seed), strict=True))
    train_fold = np.array([fold_of[g] for g in train_groups])
    test_fold = np.array([fold_of[g] for g in test_groups])
    p = np.empty(len(test_rows))
    band = np.empty(len(test_rows), dtype=object)
    for f in range(k):
        test = test_fold == f
        if not test.any():
            continue
        keep = train_fold != f
        rows = [r for r, m in zip(train_rows, keep, strict=True) if m]
        inner = cross_fit(rows, y[keep], list(train_groups[keep]), names, k - 1, l2, seed)
        bands = choose(inner, y[keep], **targets)
        model = DecisionModel(names, l2).fit(rows, y[keep])
        p[test] = model.predict([r for r, m in zip(test_rows, test, strict=True) if m])
        band[test] = bands.assign(p[test])
    return p, band
