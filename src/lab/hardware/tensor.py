"""Tensor and pipeline parallelism: splitting one model across GPUs instead of the batch.

**Tensor parallel.** A matrix multiplication ``y = x W`` can be split by the columns of ``W``: each
of ``p`` GPUs computes ``y`` for its ``1/p`` of the output features, from the whole ``x``. The next
multiplication is split by the rows of its weight, so each GPU multiplies only its own slice of
features and contributes a partial sum; one all-reduce adds them. An MLP (gate and up by
columns, down by rows) and an attention layer (heads by columns, the output projection by rows)
each need exactly one all-reduce in the forward pass and one in the backward pass. The weights
and the work shrink by ``p``; the price is two all-reduces of the activations per block, on
every token, which only a fast link between the GPUs pays back.

**Pipeline parallel.** The layers are cut into ``p`` stages on ``p`` GPUs, and the batch into ``m``
micro-batches that flow through the stages. While the first micro-batch is still entering the
pipeline, the later stages wait, and at the end the first ones wait: the *bubble*, a share
``(p - 1) / (m + p - 1)`` of the time, small only when ``m`` is much larger than ``p``.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


class ParallelMLP(nn.Module):
    """This rank's slice of a SwiGLU MLP (``lab.model.gpt.MLP``): the gate and up projections'
    output features ``rank/p .. (rank+1)/p``, and the matching input features of the down
    projection. ``forward`` returns the full output after one all-reduce."""

    def __init__(self, mlp: nn.Module, rank: int, world: int, group=None):
        super().__init__()
        hidden = mlp.up.out_features
        if hidden % world:
            raise ValueError("the MLP's width must split evenly")
        part = slice(rank * hidden // world, (rank + 1) * hidden // world)
        self.gate = nn.Parameter(mlp.gate.weight.detach()[part].clone())
        self.up = nn.Parameter(mlp.up.weight.detach()[part].clone())
        self.down = nn.Parameter(mlp.down.weight.detach()[:, part].clone())
        self.group = group

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _Copy.apply(x, self.group)
        partial = F.linear(F.silu(F.linear(x, self.gate)) * F.linear(x, self.up), self.down)
        return _AllReduce.apply(partial, self.group)


class _AllReduce(torch.autograd.Function):
    """Sum over the ranks in the forward pass; in the backward pass the gradient of the sum is
    the same on every rank, so it passes through (its all-reduce sits before the column split)."""

    @staticmethod
    def forward(ctx, x, group):
        y = x.clone()
        dist.all_reduce(y, group=group)
        return y

    @staticmethod
    def backward(ctx, g):
        return g, None


class _Copy(torch.autograd.Function):
    """The input of the column split: the same on every rank in the forward pass; in the backward
    pass each rank holds the gradient from its slice only, and the all-reduce sums them."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x

    @staticmethod
    def backward(ctx, g):
        g = g.clone()
        dist.all_reduce(g, group=ctx.group)
        return g, None


def tp_bytes_per_token(d_model: int, layers: int, elt: int = 2) -> float:
    """Activations a tensor-parallel group all-reduces per token in one training step: two per
    block in the forward pass (after attention and after the MLP) and two in the backward."""
    return 4 * layers * d_model * elt


def bubble(stages: int, micro_batches: int) -> float:
    """The idle share of a pipeline with ``stages`` GPUs and ``micro_batches`` (GPipe and 1F1B
    alike; 1F1B only lowers the activations each stage holds)."""
    return (stages - 1) / (micro_batches + stages - 1)
