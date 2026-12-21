"""The lab's own scaling law: compute per run, IsoFLOP curves, and a fit of loss on size and data.

Compute is counted as chapter 07 counts it: every weight that multiplies a token costs two FLOPs
forward and four backward, and attention adds ``q k^T`` and ``pattern v``. For a mixture of
experts only the experts a token passes through count (active parameters). The size ``N`` of a
model is the count nanochat uses for its scaling laws: the matrices that multiply a token,
the unembedding included and the embedding (a lookup) not.

Two fits, as in Hoffmann et al. (Chinchilla):

- **IsoFLOP**: at each compute budget several sizes are trained; the loss against
  ``log N`` is a valley, a parabola fitted to it gives the best size at that budget, and a line
  through the best sizes in log-log gives ``N_opt`` as a power of ``C``.
- **Parametric**: ``L(N, D) = E + A / N^alpha + B / D^beta`` fitted to every run at once with a
  Huber loss on the logarithm, from a grid of starting points.

>>> from lab.model.gpt import GPTConfig
>>> cfg = GPTConfig(vocab=4096, d_model=128, n_layers=4, n_heads=4, max_seq=256)
>>> size(cfg)  # 4 blocks of 4 d^2 + 3 d hidden, and d vocab for the unembedding
1327104
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
import torch

from lab.model.gpt import GPT, GPTConfig


def _counts(cfg: GPTConfig) -> dict[str, int]:
    raise NotImplementedError


def size(cfg: GPTConfig, active: bool = True) -> int:
    """Matrices that multiply a token, the unembedding included, the embedding not. With
    ``active`` a mixture counts only ``top_k`` of its experts."""
    raise NotImplementedError


def total_params(cfg: GPTConfig) -> int:
    raise NotImplementedError


def attention_width(cfg: GPTConfig) -> tuple[int, int]:
    """Widths of the score and value products per token: ``q k^T`` and ``pattern v``."""
    raise NotImplementedError


def flops_per_token(cfg: GPTConfig, seq: int) -> int:
    """Training FLOPs per token: three times the forward pass (lab.model.count's rule)."""
    raise NotImplementedError


def run_flops(cfg: GPTConfig, tokens: int, seq: int) -> float:
    raise NotImplementedError


# --- IsoFLOP ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Point:
    """One finished run: its size, its tokens, its compute, its final loss."""

    name: str
    n: int
    d: int
    c: float
    loss: float


@dataclass(frozen=True)
class Valley:
    budget: float
    n_opt: float
    loss_opt: float
    coeffs: tuple[float, float, float]  # loss = a x^2 + b x + c in x = log10 N


def isoflop_valley(points: list[Point], budget: float) -> Valley:
    """Fit a parabola in ``log10 N`` to the runs of one budget; its minimum is the best size."""
    raise NotImplementedError


def power_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """``y = k x^e`` fitted as a line in log-log: returns ``(e, k)``."""
    raise NotImplementedError


# --- parametric fit ----------------------------------------------------------------------------


@dataclass(frozen=True)
class LawFit:
    """``L(N, D) = E + A / N^alpha + B / D^beta``."""

    e: float
    a: float
    alpha: float
    b: float
    beta: float

    def loss(self, n: float, d: float) -> float:
        raise NotImplementedError

    def optimum(self, c: float, flops_per_param_token: float = 6.0) -> tuple[float, float]:
        """The ``N`` and ``D`` that minimize the loss at compute ``c = k N D``: setting the
        derivative to zero gives ``N = G (c / k)^(beta / (alpha + beta))``."""
        raise NotImplementedError


def fit_law(points: list[Point], delta: float = 1e-3) -> LawFit:
    """Huber loss on ``log L``, minimized by L-BFGS from a grid of starting points (Hoffmann
    et al.'s procedure; Besiroglu et al. showed it needs a careful optimizer)."""
    raise NotImplementedError
