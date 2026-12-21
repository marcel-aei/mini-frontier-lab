"""Low-rank adaptation: train a small update ``B A`` next to each frozen weight matrix.

A linear layer ``y = W x`` becomes ``y = W x + (alpha / r) B A x`` with ``A`` of shape (r, in)
and ``B`` of shape (out, r). ``B`` starts at zero, so the adapted model starts as the frozen one.
Only ``A`` and ``B`` train: ``r (in + out)`` numbers per matrix instead of ``in * out``, and no
optimizer state for the frozen weights. After training ``merge_lora`` folds the update into
``W``, and the model runs as fast as before.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        raise NotImplementedError

    @property
    def weight(self) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def merged(self) -> nn.Linear:
        raise NotImplementedError


def add_lora(
    model: nn.Module, rank: int, alpha: float = 16.0, targets: tuple[str, ...] | None = None
) -> int:
    """Freeze ``model`` and wrap linear layers in a ``LoRALinear``: every one in the blocks of a
    lab model, or, for another model, those whose attribute name is in ``targets``. Returns the
    number of wrapped layers."""
    raise NotImplementedError


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    raise NotImplementedError


def merge_lora(model: nn.Module) -> None:
    """Fold every adapter into its weight and unfreeze the model."""
    raise NotImplementedError


def lora_count(shapes: list[tuple[int, int]], rank: int) -> int:
    """Trainable numbers of rank-``rank`` adapters on matrices of shape (out, in)."""
    raise NotImplementedError
