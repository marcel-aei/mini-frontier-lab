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
    with torch.device("meta"):
        model = GPT(cfg)
    out = {"embed": 0, "unembed": 0, "matrices": 0, "experts": 0, "other": 0}
    for name, p in model.named_parameters():
        if name.startswith("embed"):
            out["embed"] += p.numel()
        elif name.startswith("unembed"):
            out["unembed"] += p.numel()
        elif ".mlp.gate" in name or ".mlp.up" in name or ".mlp.down" in name:
            if cfg.n_experts:
                out["experts"] += p.numel()
            else:
                out["matrices"] += p.numel()
        elif p.dim() >= 2:
            out["matrices"] += p.numel()
        else:
            out["other"] += p.numel()
    return out


def size(cfg: GPTConfig, active: bool = True) -> int:
    """Matrices that multiply a token, the unembedding included, the embedding not. With
    ``active`` a mixture counts only ``top_k`` of its experts."""
    c = _counts(cfg)
    experts = c["experts"] * (cfg.top_k / cfg.n_experts if active and cfg.n_experts else 1)
    return int(c["matrices"] + c["unembed"] + experts)


def total_params(cfg: GPTConfig) -> int:
    return sum(_counts(cfg).values())


def attention_width(cfg: GPTConfig) -> tuple[int, int]:
    """Widths of the score and value products per token: ``q k^T`` and ``pattern v``."""
    if cfg.kv_latent:
        return cfg.n_heads * (cfg.d_head + cfg.rotary_dim), cfg.n_heads * cfg.d_head
    return cfg.n_heads * cfg.d_head, cfg.n_heads * cfg.d_head


def flops_per_token(cfg: GPTConfig, seq: int) -> int:
    """Training FLOPs per token: three times the forward pass (lab.model.count's rule)."""
    qk, pv = attention_width(cfg)
    forward = 2 * size(cfg) + cfg.n_layers * 2 * seq * (qk + pv)
    return 3 * forward


def run_flops(cfg: GPTConfig, tokens: int, seq: int) -> float:
    return float(flops_per_token(cfg, seq)) * tokens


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
    x = np.log10([p.n for p in points])
    y = np.array([p.loss for p in points])
    a, b, c = np.polyfit(x, y, 2)
    if a <= 0:
        raise ValueError(f"no valley at {budget:.1e}: the loss does not curve upward")
    x_opt = -b / (2 * a)
    return Valley(budget, 10**x_opt, float(a * x_opt**2 + b * x_opt + c), (a, b, c))


def power_fit(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """``y = k x^e`` fitted as a line in log-log: returns ``(e, k)``."""
    e, logk = np.polyfit(np.log10(xs), np.log10(ys), 1)
    return float(e), float(10**logk)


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
        return self.e + self.a / n**self.alpha + self.b / d**self.beta

    def optimum(self, c: float, flops_per_param_token: float = 6.0) -> tuple[float, float]:
        """The ``N`` and ``D`` that minimize the loss at compute ``c = k N D``: setting the
        derivative to zero gives ``N = G (c / k)^(beta / (alpha + beta))``."""
        g = (self.alpha * self.a / (self.beta * self.b)) ** (1 / (self.alpha + self.beta))
        n = g * (c / flops_per_param_token) ** (self.beta / (self.alpha + self.beta))
        return n, c / flops_per_param_token / n


def fit_law(points: list[Point], delta: float = 1e-3) -> LawFit:
    """Huber loss on ``log L``, minimized by L-BFGS from a grid of starting points (Hoffmann
    et al.'s procedure; Besiroglu et al. showed it needs a careful optimizer)."""
    n = torch.tensor([p.n for p in points], dtype=torch.float64)
    d = torch.tensor([p.d for p in points], dtype=torch.float64)
    y = torch.tensor([p.loss for p in points], dtype=torch.float64).log()
    best, best_value = None, math.inf
    grid = itertools.product(
        [0.0, 0.5, 1.0], [0.0, 5.0, 10.0], [0.2, 0.5], [0.0, 5.0, 10.0], [0.2, 0.5]
    )
    for e0, a0, al0, b0, be0 in grid:
        theta = torch.tensor([e0, a0, al0, b0, be0], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([theta], max_iter=200, line_search_fn="strong_wolfe")

        def objective(theta=theta, opt=opt):
            opt.zero_grad()
            e, a, al, b, be = theta
            pred = torch.logsumexp(
                torch.stack([a - al * n.log(), b - be * d.log(), e.expand_as(n)]), dim=0
            )
            value = torch.nn.functional.huber_loss(pred, y, delta=delta, reduction="sum")
            value.backward()
            return value

        try:
            opt.step(objective)
        except RuntimeError:
            continue
        with torch.no_grad():
            e, a, al, b, be = theta
            pred = torch.logsumexp(
                torch.stack([a - al * n.log(), b - be * d.log(), e.expand_as(n)]), dim=0
            )
            value = float(torch.nn.functional.huber_loss(pred, y, delta=delta, reduction="sum"))
        if math.isfinite(value) and value < best_value:
            best, best_value = theta.detach().clone(), value
    e, a, al, b, be = best.tolist()
    return LawFit(math.exp(e), math.exp(a), al, math.exp(b), be)
