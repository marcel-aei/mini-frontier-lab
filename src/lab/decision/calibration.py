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
    raise NotImplementedError


def ece(p: Sequence[float], y: Sequence[bool], bins: int = 10) -> float:
    raise NotImplementedError


def reliability(p: Sequence[float], y: Sequence[bool], bins: int = 10):
    """(mean prediction, observed share, n) per non-empty bin: the reliability diagram."""
    raise NotImplementedError


def ece_interval(
    p: Sequence[float],
    y: Sequence[bool],
    groups: Sequence[str],
    bins: int = 10,
    draws: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(ECE, low, high): the 95 percent basic bootstrap interval over the groups (tasks)."""
    raise NotImplementedError


def log_loss(p: Sequence[float], y: Sequence[bool], eps: float = 1e-6) -> float:
    raise NotImplementedError


def brier(p: Sequence[float], y: Sequence[bool]) -> float:
    raise NotImplementedError


def auc(p: Sequence[float], y: Sequence[bool]) -> float:
    """The probability that a random success gets a higher score than a random failure (ties
    count half): the Mann-Whitney statistic."""
    raise NotImplementedError
