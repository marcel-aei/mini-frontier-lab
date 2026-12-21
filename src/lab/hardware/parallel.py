"""Data parallelism from scratch: DDP with gradient buckets, and sharding in three ZeRO stages.

**Data parallel (DDP).** Every GPU holds the whole model and trains on its own part of the batch;
before the optimizer step the gradients are averaged over the GPUs, so every copy takes the same
step. Averaging one tensor at a time costs one message latency per parameter, so the gradients
are packed into *buckets* of a few megabytes. And since the backward pass produces the last
layer's gradients first, a full bucket can be sent while the backward pass is still computing
the earlier layers: communication overlaps computation. ``DataParallel`` does both.

**Sharding (ZeRO).** Data parallelism keeps ``p`` identical copies of the weights, gradients and
optimizer state. ZeRO keeps one: stage 1 gives each GPU the optimizer state of a ``1/p`` slice of
the parameters (the gradients are reduce-scattered instead of all-reduced, each GPU updates its
slice, the new weights are all-gathered); stage 2 also drops the gradients outside the slice;
stage 3 also drops the weights, and gathers each block's weights just before the block runs,
forward and backward (FSDP). ``Sharded`` does stage 3 per block, on flat parameters.

Both run on any ``torch.distributed`` backend; the tests compare them with one process on the
whole batch, on CPU processes with gloo.
"""

from __future__ import annotations

import torch
import torch.distributed as dist
from torch import nn

from lab.hardware import collectives as C


class DataParallel:
    """Averages the gradients of ``model`` over the ranks, in buckets of ``bucket_mb``, started
    as soon as a bucket is complete (``overlap``) or all at the end."""

    def __init__(self, model: nn.Module, bucket_mb: float = 25.0, overlap: bool = True, group=None):
        raise NotImplementedError

    def _on_grad(self, p: torch.Tensor) -> None:
        raise NotImplementedError

    def _launch(self, i: int) -> None:
        raise NotImplementedError

    def finish(self) -> None:
        """Call after ``loss.backward()``: waits for the buckets and writes the averages back."""
        raise NotImplementedError

    def close(self) -> None:
        """Remove the hooks, so that the model can be freed."""
        raise NotImplementedError


class Sharded:
    """ZeRO stage 3 on the blocks of ``model``: every unit (each module in ``units``, and the
    rest of the model as one root unit) keeps a flat ``1/p`` slice of its parameters in fp32 on
    each rank. A unit's weights are all-gathered before it runs and dropped after; in the
    backward pass gathered again, and its gradients reduce-scattered into the slice. The
    optimizer (``make_opt``, e.g. AdamW) sees only the slices: its state is sharded too.

    ``ring``: use the course's ring collectives instead of the backend's built-in ones."""

    def __init__(
        self, model: nn.Module, units: list[nn.Module], make_opt, ring: bool = False, group=None
    ):
        raise NotImplementedError

    def begin(self) -> None:
        """Before the forward pass: the root unit (embedding, head) stays gathered for the step."""
        raise NotImplementedError

    def step(self) -> None:
        """After ``loss.backward()``: the optimizer on the slices; the root is dropped."""
        raise NotImplementedError

    def close(self) -> None:
        """Remove the hooks, so that the model can be freed (see ``DataParallel.close``)."""
        raise NotImplementedError

    def shard_bytes(self) -> int:
        raise NotImplementedError

    def reduce_scatter(self, flat: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def all_gather(self, chunk: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class _Unit:
    """The parameters of one module as a flat, padded vector; this rank keeps one slice."""

    def __init__(self, params: list[nn.Parameter], owner: Sharded):
        raise NotImplementedError

    def gather(self) -> None:
        raise NotImplementedError

    def free(self) -> None:
        raise NotImplementedError

    def _on_grad(self, p: torch.Tensor) -> None:
        raise NotImplementedError

    def _reduce(self) -> None:
        raise NotImplementedError

    def flush(self) -> None:
        """A unit whose gradients never all arrived (a parameter the loss does not use)."""
        raise NotImplementedError
