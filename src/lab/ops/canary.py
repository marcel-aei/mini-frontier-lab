"""How many requests a canary needs before it can tell a worse model from the old one.

A canary sends a small share of the requests to the new version and compares a signal: a share of
requests, such as "solved" or "stopped at the step limit". ``needed`` is the number of requests each
version must get so that a difference between two given shares is found with probability ``power``,
while a new version that is no worse is held back with probability ``alpha`` only (one-sided, normal
approximation). What is needed falls with the square of the difference, so the choice of the
signal matters more than the size of the canary.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np


def needed(old: float, new: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """Requests per version, both versions getting as many."""
    if old == new:
        raise ValueError("no difference, no number of requests finds it")
    z, pooled = NormalDist().inv_cdf, (old + new) / 2
    root = z(1 - alpha) * math.sqrt(2 * pooled * (1 - pooled))
    root += z(power) * math.sqrt(old * (1 - old) + new * (1 - new))
    return math.ceil((root / (old - new)) ** 2)


def worse(k_old: int, n_old: int, k_new: int, n_new: int, bad: bool, alpha: float = 0.05) -> bool:
    """Whether the new version is worse beyond chance. ``bad``: the signal counts something bad
    (stops), so more of it is worse; otherwise something good (solved)."""
    pooled = (k_old + k_new) / (n_old + n_new)
    spread = math.sqrt(pooled * (1 - pooled) * (1 / n_old + 1 / n_new))
    if spread == 0:
        return False
    z = (k_new / n_new - k_old / n_old) / spread * (1 if bad else -1)
    return z > NormalDist().inv_cdf(1 - alpha)


def found(old: np.ndarray, new: np.ndarray, n: int, bad: bool, repeats: int = 2000,
          seed: int = 0, alpha: float = 0.05) -> int:  # fmt: skip
    """In how many of ``repeats`` canaries the new version is recognized as worse, each with
    ``n`` requests per version drawn from recorded outcomes."""
    rng = np.random.default_rng(seed)
    a = rng.choice(np.asarray(old, float), (repeats, n)).sum(1)
    b = rng.choice(np.asarray(new, float), (repeats, n)).sum(1)
    return sum(worse(int(x), n, int(y), n, bad, alpha) for x, y in zip(a, b, strict=True))
