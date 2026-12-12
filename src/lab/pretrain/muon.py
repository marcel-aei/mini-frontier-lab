"""Muon: momentum, then the update matrix orthogonalized by a Newton-Schulz iteration.

AdamW scales every number of the gradient by its own running size. For a weight matrix that
ignores the structure: the gradient of a linear layer is dominated by a few directions, and
AdamW's update follows them. Muon takes the momentum ``M`` of the gradient and replaces it by
the nearest semi-orthogonal matrix ``U V^T`` (``M = U S V^T``): every direction in which the
layer changes gets the same step. A Newton-Schulz iteration computes it with five
multiplications of small matrices, no SVD needed.

Muon is only for the matrices inside the blocks. The embedding is a lookup table and the
unembedding a classifier; both, and the gains of the norms, stay with AdamW (as in nanochat and
modded-nanogpt, where Muon comes from).

>>> import torch
>>> g = torch.randn(64, 32)
>>> s = torch.linalg.svdvals(newton_schulz(g))
>>> bool(s.min() > 0.5 and s.max() < 1.3)  # every direction about the same size
True
"""

from __future__ import annotations

import torch
from torch import nn

# Keller Jordan's quintic: a x + b x^3 + c x^5, steep at zero, so that five steps push every
# singular value above about 0.0015 (relative to the largest) into about [0.68, 1.2] instead of
# converging exactly to 1; smaller ones, as in a low-rank gradient, stay smaller
COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(g: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """The orthogonalized ``g`` (one matrix, or a stack of them in the leading dimensions)."""
    a, b, c = COEFFS
    x = g.float()
    tall = x.shape[-2] > x.shape[-1]
    if tall:  # iterate on the wide side: X X^T is the smaller product
        x = x.transpose(-2, -1)
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)  # every singular value at most 1
    for _ in range(steps):
        gram = x @ x.transpose(-2, -1)
        x = a * x + (b * gram + c * gram @ gram) @ x
    if tall:
        x = x.transpose(-2, -1)
    return x.to(g.dtype)


class Muon(torch.optim.Optimizer):
    """Nesterov momentum, orthogonalized, scaled by ``sqrt(max(1, rows / cols))``, with
    decoupled weight decay. Three-dimensional parameters (the experts of a mixture) are a stack
    of matrices, each orthogonalized on its own."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.0):
        super().__init__(params, {"lr": lr, "momentum": momentum, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr, mu, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                buf = self.state[p].setdefault("momentum", torch.zeros_like(p))
                buf.mul_(mu).add_(p.grad)
                update = newton_schulz(p.grad + mu * buf)  # Nesterov: look one step ahead
                rows, cols = p.shape[-2], p.shape[-1]
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(update, alpha=-lr * max(1.0, rows / cols) ** 0.5)


def matrix_params(model: nn.Module) -> list[nn.Parameter]:
    """The matrices inside the blocks: attention, MLP, experts and router."""
    return [p for p in model.blocks.parameters() if p.dim() >= 2]


class Optimizers:
    """Several optimizers stepped together, with one list of parameter groups for the
    schedule. Each group remembers its peak learning rate in ``peak_lr``."""

    def __init__(self, *opts: torch.optim.Optimizer):
        self.opts = opts
        self.param_groups = [g for o in opts for g in o.param_groups]
        for g in self.param_groups:
            g["peak_lr"] = g["lr"]

    def step(self) -> None:
        for o in self.opts:
            o.step()

    def zero_grad(self) -> None:
        for o in self.opts:
            o.zero_grad(set_to_none=True)

    def scale(self, factor: float) -> None:
        """Set every group's learning rate to ``factor`` times its peak."""
        for g in self.param_groups:
            g["lr"] = g["peak_lr"] * factor

    def state_dict(self) -> list[dict]:
        return [o.state_dict() for o in self.opts]

    def load_state_dict(self, states: list[dict]) -> None:
        for o, s in zip(self.opts, states, strict=True):
            o.load_state_dict(s)
        # torch replaces the group dicts on load: point the schedule at the new ones, or it
        # sets the rate of groups no optimizer reads any more
        self.param_groups = [g for o in self.opts for g in o.param_groups]


def make_optimizer(
    model: nn.Module,
    kind: str,
    lr: float,
    adam_lr: float = 3e-3,
    weight_decay: float = 0.0,
) -> Optimizers:
    """``muon``: Muon at ``lr`` for the block matrices, AdamW at ``adam_lr`` for the rest.
    ``adamw``: AdamW at ``lr`` for everything, weight decay on the matrices only."""
    matrices = matrix_params(model)
    ids = {id(p) for p in matrices}
    rest = [p for p in model.parameters() if id(p) not in ids]
    betas = (0.9, 0.95)
    if kind == "muon":
        return Optimizers(
            Muon(matrices, lr=lr, weight_decay=weight_decay),
            torch.optim.AdamW(rest, lr=adam_lr, betas=betas, weight_decay=0.0),
        )
    if kind == "adamw":
        decay = matrices + [p for p in rest if p.dim() >= 2]
        ids = {id(p) for p in decay}
        other = [p for p in model.parameters() if id(p) not in ids]
        return Optimizers(
            torch.optim.AdamW(
                [
                    {"params": decay, "weight_decay": weight_decay},
                    {"params": other, "weight_decay": 0.0},
                ],
                lr=lr,
                betas=betas,
            )
        )
    raise ValueError(f"unknown optimizer {kind!r}")
