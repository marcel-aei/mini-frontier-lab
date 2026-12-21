"""Does a probability mean what it says? Calibration and the scores that reward honest ones.

A decision on a probability is a threshold: accept a result when the predicted success is at
least 0.95, send a request to the own model when it is at least 0.8. The threshold only buys
what it promises if, among all cases with a predicted 0.95, about 95 percent succeed. That is
calibration, and it is separate from ranking: a model that orders cases perfectly can still say
0.99 where 0.7 is true.

* ``ece``: expected calibration error, equal-width bins, the gap between the mean prediction and
  the observed share per bin, weighted by the bin's size.
* ``ece_interval``: ECE with a 95 percent interval that resamples whole tasks. The episodes of
  one task are correlated (the same hard ticket fails for every agent), so resampling single
  episodes would give an interval that is too narrow. Binned ECE is biased upward (noise in a
  bin always adds to its gap) and resampling adds that bias again, so the interval is the basic
  bootstrap: reflected around the estimate and cut at zero.
* ``log_loss`` and ``brier``: proper scoring rules. Their expected value is lowest only when the
  reported probability is the true one, which is why the decision model is trained on log loss.
* ``auc``: how well the probability ranks successes above failures, independent of calibration.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _bins(p: np.ndarray, bins: int) -> np.ndarray:
    edges = np.linspace(0, 1, bins + 1)
    return np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)


def ece(p: Sequence[float], y: Sequence[bool], bins: int = 10) -> float:
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = _bins(p, bins)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def reliability(p: Sequence[float], y: Sequence[bool], bins: int = 10):
    """(mean prediction, observed share, n) per non-empty bin: the reliability diagram."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    idx = _bins(p, bins)
    return [
        (float(p[idx == b].mean()), float(y[idx == b].mean()), int((idx == b).sum()))
        for b in range(bins)
        if (idx == b).any()
    ]


def ece_interval(
    p: Sequence[float],
    y: Sequence[bool],
    groups: Sequence[str],
    bins: int = 10,
    draws: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(ECE, low, high): the 95 percent basic bootstrap interval over the groups (tasks)."""
    p, y, groups = np.asarray(p, float), np.asarray(y, float), np.asarray(groups)
    names = np.unique(groups)
    members = [np.flatnonzero(groups == g) for g in names]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        i = np.concatenate([members[k] for k in rng.integers(0, len(names), len(names))])
        vals.append(ece(p[i], y[i], bins))
    e = ece(p, y, bins)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return e, min(e, max(0.0, 2 * e - float(hi))), max(e, 2 * e - float(lo))


def log_loss(p: Sequence[float], y: Sequence[bool], eps: float = 1e-6) -> float:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(p: Sequence[float], y: Sequence[bool]) -> float:
    return float(((np.asarray(p, float) - np.asarray(y, float)) ** 2).mean())


def auc(p: Sequence[float], y: Sequence[bool]) -> float:
    """The probability that a random success gets a higher score than a random failure (ties
    count half): the Mann-Whitney statistic."""
    p, y = np.asarray(p, float), np.asarray(y, bool)
    pos, neg = p[y], p[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(greater / (len(pos) * len(neg)))
