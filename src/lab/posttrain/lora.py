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
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        # On the device of the frozen weight; in float32 even next to a bf16 weight, so that the
        # optimizer updates small numbers without rounding them away.
        kw = {
            "device": base.weight.device,
            "dtype": torch.promote_types(base.weight.dtype, torch.float32),
        }
        self.A = nn.Parameter(torch.empty(rank, base.in_features, **kw))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, **kw))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        for p in base.parameters():
            p.requires_grad_(False)

    @property
    def weight(self) -> torch.Tensor:
        return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        update = (x.to(self.A.dtype) @ self.A.T @ self.B.T) * self.scale
        return self.base(x) + update.to(x.dtype)

    def merged(self) -> nn.Linear:
        with torch.no_grad():
            self.base.weight += (self.scale * self.B @ self.A).to(self.base.weight.dtype)
        for p in self.base.parameters():
            p.requires_grad_(True)
        return self.base


def add_lora(
    model: nn.Module, rank: int, alpha: float = 16.0, targets: tuple[str, ...] | None = None
) -> int:
    """Freeze ``model`` and wrap linear layers in a ``LoRALinear``: every one in the blocks of a
    lab model, or, for another model, those whose attribute name is in ``targets``. Returns the
    number of wrapped layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    root = getattr(model, "blocks", model) if targets is None else model
    n = 0
    for parent in list(root.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear) and (targets is None or name in targets):
                setattr(parent, name, LoRALinear(child, rank, alpha))
                n += 1
    return n


def lora_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [p for m in model.modules() if isinstance(m, LoRALinear) for p in (m.A, m.B)]


def merge_lora(model: nn.Module) -> None:
    """Fold every adapter into its weight and unfreeze the model."""
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, name, child.merged())
    for p in model.parameters():
        p.requires_grad_(True)


def lora_count(shapes: list[tuple[int, int]], rank: int) -> int:
    """Trainable numbers of rank-``rank`` adapters on matrices of shape (out, in)."""
    return sum(rank * (o + i) for o, i in shapes)
