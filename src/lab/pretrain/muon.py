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
    raise NotImplementedError


class Muon(torch.optim.Optimizer):
    """Nesterov momentum, orthogonalized, scaled by ``sqrt(max(1, rows / cols))``, with
    decoupled weight decay. Three-dimensional parameters (the experts of a mixture) are a stack
    of matrices, each orthogonalized on its own."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, weight_decay: float = 0.0):
        raise NotImplementedError

    @torch.no_grad()
    def step(self) -> None:
        raise NotImplementedError


def matrix_params(model: nn.Module) -> list[nn.Parameter]:
    """The matrices inside the blocks: attention, MLP, experts and router."""
    raise NotImplementedError


class Optimizers:
    """Several optimizers stepped together, with one list of parameter groups for the
    schedule. Each group remembers its peak learning rate in ``peak_lr``."""

    def __init__(self, *opts: torch.optim.Optimizer):
        raise NotImplementedError

    def step(self) -> None:
        raise NotImplementedError

    def zero_grad(self) -> None:
        raise NotImplementedError

    def scale(self, factor: float) -> None:
        """Set every group's learning rate to ``factor`` times its peak."""
        raise NotImplementedError

    def state_dict(self) -> list[dict]:
        raise NotImplementedError

    def load_state_dict(self, states: list[dict]) -> None:
        raise NotImplementedError


def make_optimizer(
    model: nn.Module,
    kind: str,
    lr: float,
    adam_lr: float = 3e-3,
    weight_decay: float = 0.0,
) -> Optimizers:
    """``muon``: Muon at ``lr`` for the block matrices, AdamW at ``adam_lr`` for the rest.
    ``adamw``: AdamW at ``lr`` for everything, weight decay on the matrices only."""
    raise NotImplementedError
