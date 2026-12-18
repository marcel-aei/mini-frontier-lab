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
        self.names = tuple(names)
        self.l2 = l2

    def _matrix(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        return np.array([[float(r[n]) for n in self.names] for r in rows], dtype=float)

    def _design(self, rows) -> np.ndarray:
        x = (self._matrix(rows) - self.mu) / self.sd
        return np.hstack([np.ones((len(x), 1)), x])

    def fit(self, rows: Sequence[Mapping[str, float]], y: Sequence[bool]) -> DecisionModel:
        x = self._matrix(rows)
        self.mu, self.sd = x.mean(0), x.std(0)
        self.sd[self.sd == 0] = 1.0  # a constant feature stays at zero
        x = self._design(rows)
        y = np.asarray(y, float)
        penalty = self.l2 * np.diag(np.r_[0.0, np.ones(x.shape[1] - 1)])  # not on the bias
        w = np.zeros(x.shape[1])
        for _ in range(100):
            p = 1 / (1 + np.exp(-x @ w))
            grad = x.T @ (p - y) + penalty @ w
            hess = (x * (p * (1 - p))[:, None]).T @ x + penalty
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.abs(step).max() < 1e-10:
                break
        self.w = w
        return self

    def logit(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        return self._design(rows) @ self.w

    def predict(self, rows: Sequence[Mapping[str, float]]) -> np.ndarray:
        return 1 / (1 + np.exp(-self.logit(rows)))

    def weights(self) -> dict[str, float]:
        """Log-odds per standard deviation of each feature: the model, read off."""
        return dict(zip(self.names, self.w[1:].tolist(), strict=True))


def folds_by_group(groups: Sequence[str], k: int, seed: int = 0) -> np.ndarray:
    """A fold number per row; all rows of a group share it."""
    names = sorted(set(groups))
    order = np.random.default_rng(seed).permutation(len(names))
    fold_of = {names[j]: i % k for i, j in enumerate(order)}
    return np.array([fold_of[g] for g in groups])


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
    y = np.asarray(y, bool)
    fold = folds_by_group(groups, k, seed)
    out = np.empty(len(rows))
    for f in range(k):
        test = fold == f
        if not test.any():
            continue
        train = [r for r, t in zip(rows, test, strict=True) if not t]
        model = DecisionModel(names, l2).fit(train, y[~test])
        out[test] = model.predict([r for r, t in zip(rows, test, strict=True) if t])
    return out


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
    y, train_groups = np.asarray(y, bool), list(train_groups)
    fold_of = dict(zip(sorted(set(train_groups) | set(test_groups)),
                       folds_by_group(sorted(set(train_groups) | set(test_groups)), k, seed)))  # fmt: skip
    train_fold = np.array([fold_of[g] for g in train_groups])
    test_fold = np.array([fold_of[g] for g in test_groups])
    out = np.empty(len(test_rows))
    for f in range(k):
        test = test_fold == f
        if not test.any():
            continue
        keep = train_fold != f
        model = DecisionModel(names, l2).fit([r for r, m in zip(train_rows, keep) if m], y[keep])
        out[test] = model.predict([r for r, m in zip(test_rows, test) if m])
    return out
