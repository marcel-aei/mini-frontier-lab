"""The decision model: typed features in, one probability out, no generated token.

A logistic regression is the smallest model that is trained on a proper scoring rule: it
minimizes log loss, so on the data it was fitted to its probabilities are calibrated by
construction, and every weight can be read (one feature, one number of log-odds). An L2 penalty
pulls the weights toward zero, which pulls the probabilities toward the base rate where data is
thin. The same head could sit on a language model's last token instead of on hand-made features;
what follows does not change: train on log loss, measure calibration on data it has not seen.

Not seen means a different *task*. Each task appears in several episodes (trials, providers),
and they share its difficulty; a model tested on another trial of a task it was trained on is
tested on what it memorized. ``cross_fit`` therefore splits by task: every prediction comes from
a model that has never seen any episode of that task.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


class DecisionModel:
    """Logistic regression with an L2 penalty on standardized features, fitted by Newton's method."""

    def __init__(self, names: Sequence[str], l2: float = 1.0):
        raise NotImplementedError

    def _matrix(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        raise NotImplementedError

    def _design(self, rows) -> np.ndarray:
        raise NotImplementedError

    def fit(self, rows: Sequence[Mapping[str, float]], y: Sequence[bool]) -> DecisionModel:
        raise NotImplementedError

    def logit(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        raise NotImplementedError

    def predict(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        raise NotImplementedError

    def weights(self) -> dict[str, float]:
        """Log-odds per standard deviation of each feature: the model, read off."""
        raise NotImplementedError


def folds_by_group(groups: Sequence[str], k: int, seed: int = 0) -> np.ndarray:
    """A fold number per row; all rows of a group share it."""
    raise NotImplementedError


def cross_fit(
    rows: Sequence[Mapping[str, float]],
    y: Sequence[bool],
    groups: Sequence[str],
    names: Sequence[str],
    k: int = 8,
    l2: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Out-of-fold probabilities: each row is predicted by a model fitted without its group."""
    raise NotImplementedError


def cross_apply(
    train_rows: Sequence[Mapping[str, float]],
    y: Sequence[bool],
    train_groups: Sequence[str],
    test_rows: Sequence[Mapping[str, float]],
    test_groups: Sequence[str],
    names: Sequence[str],
    k: int = 8,
    l2: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Predictions for other episodes of the same tasks (another deployment, say): each test row
    comes from a model fitted on the training rows of *other* tasks only."""
    raise NotImplementedError
