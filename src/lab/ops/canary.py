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
    raise NotImplementedError


def worse(k_old: int, n_old: int, k_new: int, n_new: int, bad: bool, alpha: float = 0.05) -> bool:
    """Whether the new version is worse beyond chance. ``bad``: the signal counts something bad
    (stops), so more of it is worse; otherwise something good (solved)."""
    raise NotImplementedError


def found(old: np.ndarray, new: np.ndarray, n: int, bad: bool, repeats: int = 2000,
          seed: int = 0, alpha: float = 0.05) -> int:  # fmt: skip
    """In how many of ``repeats`` canaries the new version is recognized as worse, each with
    ``n`` requests per version drawn from recorded outcomes."""
    raise NotImplementedError
