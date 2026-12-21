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
        self.model, self.overlap, self.group = model, overlap, group
        self.world = dist.get_world_size(group)
        for p in model.parameters():  # every copy starts from rank 0's weights
            dist.broadcast(p.data, src=C._peer(group, 0), group=group)
        params = [p for p in model.parameters() if p.requires_grad]
        self.buckets: list[list[nn.Parameter]] = []
        size, limit = 0, bucket_mb * 2**20
        for p in reversed(params):  # the order in which the backward pass finishes them
            if not self.buckets or size + p.numel() * p.element_size() > limit:
                self.buckets.append([])
                size = 0
            self.buckets[-1].append(p)
            size += p.numel() * p.element_size()
        self.bucket_of = {id(p): i for i, b in enumerate(self.buckets) for p in b}
        self._pending: list = []
        self._ready = [0] * len(self.buckets)
        # the hooks live in autograd, where the garbage collector cannot see that they keep
        # this object, and through it the model, alive: close() removes them
        self.hooks = [p.register_post_accumulate_grad_hook(self._on_grad) for p in params]

    def _on_grad(self, p: torch.Tensor) -> None:
        i = self.bucket_of[id(p)]
        self._ready[i] += 1
        if self.overlap and self._ready[i] == len(self.buckets[i]):
            self._launch(i)

    def _launch(self, i: int) -> None:
        flat = torch.cat([p.grad.reshape(-1) for p in self.buckets[i]])
        work = dist.all_reduce(flat, group=self.group, async_op=True)
        self._pending.append((i, flat, work))

    def finish(self) -> None:
        """Call after ``loss.backward()``: waits for the buckets and writes the averages back."""
        if not self.overlap:
            for i in range(len(self.buckets)):
                self._launch(i)
        for i, flat, work in self._pending:
            work.wait()
            flat /= self.world
            offset = 0
            for p in self.buckets[i]:
                n = p.numel()
                p.grad.copy_(flat[offset : offset + n].view_as(p.grad))
                offset += n
        self._pending, self._ready = [], [0] * len(self.buckets)

    def close(self) -> None:
        """Remove the hooks, so that the model can be freed."""
        for h in self.hooks:
            h.remove()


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
        self.model, self.group, self.ring = model, group, ring
        self.rank, self.world = dist.get_rank(group), dist.get_world_size(group)
        for p in model.parameters():
            dist.broadcast(p.data, src=C._peer(group, 0), group=group)
        inside = {id(p) for u in units for p in u.parameters()}
        root = [p for p in model.parameters() if id(p) not in inside]
        self.units = [_Unit(list(u.parameters()), self) for u in units]
        self.root = _Unit(root, self)
        self.hooks = [h for u in [*self.units, self.root] for h in u.hooks]
        for unit, module in zip(self.units, units):
            self.hooks += [
                module.register_forward_pre_hook(lambda m, a, unit=unit: unit.gather()),
                module.register_forward_hook(lambda m, a, out, unit=unit: unit.free()),
                module.register_full_backward_pre_hook(lambda m, g, unit=unit: unit.gather()),
            ]
        self.opt = make_opt([u.shard for u in [*self.units, self.root]])

    def begin(self) -> None:
        """Before the forward pass: the root unit (embedding, head) stays gathered for the step."""
        self.root.gather()

    def step(self) -> None:
        """After ``loss.backward()``: the optimizer on the slices; the root is dropped."""
        for u in [*self.units, self.root]:
            u.flush()
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.root.free()

    def close(self) -> None:
        """Remove the hooks, so that the model can be freed (see ``DataParallel.close``)."""
        for h in self.hooks:
            h.remove()

    def shard_bytes(self) -> int:
        return sum(u.shard.numel() * u.shard.element_size() for u in [*self.units, self.root])

    def reduce_scatter(self, flat: torch.Tensor) -> torch.Tensor:
        if self.ring:
            return C.ring_reduce_scatter(flat, self.group)
        out = flat.new_empty(flat.numel() // self.world)
        dist.reduce_scatter_tensor(out, flat, group=self.group)
        return out

    def all_gather(self, chunk: torch.Tensor) -> torch.Tensor:
        if self.ring:
            return C.ring_all_gather(chunk, self.group)
        out = chunk.new_empty(chunk.numel() * self.world)
        dist.all_gather_into_tensor(out, chunk, group=self.group)
        return out


class _Unit:
    """The parameters of one module as a flat, padded vector; this rank keeps one slice."""

    def __init__(self, params: list[nn.Parameter], owner: Sharded):
        self.params, self.owner = params, owner
        self.shapes = [p.shape for p in params]
        self.numels = [p.numel() for p in params]
        total = sum(self.numels)
        self.size = total + (-total) % owner.world
        flat = torch.zeros(self.size, device=params[0].device if params else "cpu")
        if params:
            flat[:total] = torch.cat([p.data.reshape(-1).float() for p in params])
        n = self.size // owner.world
        self.shard = nn.Parameter(flat[owner.rank * n : (owner.rank + 1) * n].clone())
        self.waiting = len(params)
        self.hooks = [p.register_post_accumulate_grad_hook(self._on_grad) for p in params]
        self.gathered = False
        self.free()

    def gather(self) -> None:
        if self.gathered or not self.params:
            return
        full = self.owner.all_gather(self.shard.data)
        offset = 0
        for p, shape, n in zip(self.params, self.shapes, self.numels):
            p.data = full[offset : offset + n].view(shape).to(p.dtype)
            offset += n
        self.gathered = True

    def free(self) -> None:
        for p in self.params:
            p.data = torch.empty(0, dtype=p.dtype, device=p.device)
        self.gathered = False

    def _on_grad(self, p: torch.Tensor) -> None:
        self.waiting -= 1
        if self.waiting == 0:  # every gradient of the unit is there: reduce-scatter it
            self._reduce()

    def _reduce(self) -> None:
        flat = torch.zeros(self.size, device=self.shard.device)
        offset = 0
        for p, n in zip(self.params, self.numels):
            if p.grad is not None:
                flat[offset : offset + n] = p.grad.reshape(-1).float()
            p.grad = None
            offset += n
        part = self.owner.reduce_scatter(flat) / self.owner.world
        self.shard.grad = part if self.shard.grad is None else self.shard.grad + part
        self.waiting = len(self.params)
        if self is not self.owner.root:
            self.free()

    def flush(self) -> None:
        """A unit whose gradients never all arrived (a parameter the loss does not use)."""
        if self.params and self.waiting != len(self.params):
            self._reduce()
