"""Equality checks of chapter 12's parallel code: each runs on several CPU processes with gloo and
compares its losses or outputs with one process doing the same work. The tests and the
checkpoint start them with ``spawn``; the functions live here, in the package, because the
processes import them by name."""

from __future__ import annotations

import gc
import os
import tempfile
import weakref

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from lab.hardware import collectives as C
from lab.model.gpt import GPT, GPTConfig

CFG = GPTConfig(vocab=64, d_model=32, n_layers=2, n_heads=2, max_seq=16)


def spawn(fn, world: int, *args) -> None:
    """Run ``fn(rank, world, *args)`` on ``world`` processes joined by gloo."""
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(_entry, args=(fn, world, os.path.join(tmp, "init"), args), nprocs=world, join=True)


def _entry(rank, fn, world, path, args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{path}", rank=rank, world_size=world)
    try:
        fn(rank, world, *args)
    finally:
        dist.destroy_process_group()


def _close(a, b, tol: float) -> None:
    if any(abs(x - y) > tol for x, y in zip(a, b, strict=True)):
        raise AssertionError(f"{a} != {b}")


def collectives(rank, world):
    x = torch.arange(10, dtype=torch.float64) + 100 * rank
    total = sum(torch.arange(10, dtype=torch.float64) + 100 * r for r in range(world))
    assert torch.equal(C.ring_all_reduce(x), total)
    flat = torch.arange(12, dtype=torch.float64) * (rank + 1)
    part = C.ring_reduce_scatter(flat)
    whole = torch.arange(12, dtype=torch.float64) * sum(r + 1 for r in range(world))
    assert torch.equal(part, whole.chunk(world)[rank])
    assert torch.equal(C.ring_all_gather(part), whole)


def reference_losses(steps: int, batch: torch.Tensor, targets: torch.Tensor) -> list[float]:
    torch.manual_seed(0)
    model = GPT(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = []
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(
            model(batch).logits.reshape(-1, 64), targets.reshape(-1)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def data():
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, 64, (4, 16), generator=g), torch.randint(0, 64, (4, 16), generator=g)


def data_parallel(rank, world, overlap, expected):
    from lab.hardware.parallel import DataParallel

    torch.manual_seed(rank)  # different starting weights: DataParallel must broadcast rank 0's
    if rank == 0:
        torch.manual_seed(0)
    model = GPT(CFG)
    ddp = DataParallel(model, bucket_mb=0.01, overlap=overlap)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x, y = data()
    x, y = x.chunk(world)[rank], y.chunk(world)[rank]
    losses = []
    for _ in range(3):
        loss = torch.nn.functional.cross_entropy(model(x).logits.reshape(-1, 64), y.reshape(-1))
        opt.zero_grad()
        loss.backward()
        ddp.finish()
        opt.step()
        t = loss.detach().clone()
        dist.all_reduce(t)
        losses.append(t.item() / world)
    assert len(ddp.buckets) > 3
    _close(losses, expected, 1e-5)
    ref = _closed(model, ddp)
    del model, ddp, opt
    _assert_freed(ref)


def _closed(model, wrapper):
    """Remove the wrapper's hooks; a weak reference to the model, to see that it can go."""
    wrapper.close()
    return weakref.ref(model)


def _assert_freed(ref) -> None:
    """Without the hooks, autograd keeps nothing that reaches the model."""
    gc.collect()
    assert ref() is None


def sharded(rank, world, ring, expected):
    from lab.hardware.parallel import Sharded

    torch.manual_seed(0)
    model = GPT(CFG)
    units = [m for b in model.blocks for m in (b.attn, b.mlp)]
    sh = Sharded(model, units, lambda ps: torch.optim.AdamW(ps, lr=1e-2), ring=ring)
    full = sum(p.numel() for p in model.parameters() if p.numel()) or 0
    x, y = data()
    x, y = x.chunk(world)[rank], y.chunk(world)[rank]
    losses = []
    for _ in range(3):
        sh.begin()
        loss = torch.nn.functional.cross_entropy(model(x).logits.reshape(-1, 64), y.reshape(-1))
        loss.backward()
        sh.step()
        t = loss.detach().clone()
        dist.all_reduce(t)
        losses.append(t.item() / world)
    assert full == 0  # outside a step every weight is dropped: only the slices remain
    total = sum(p.numel() for p in GPT(CFG).parameters())
    assert sh.shard_bytes() <= 4 * (total / world + 2 * len(units) + 2)
    _close(losses, expected, 1e-5)
    ref = _closed(model, sh)
    del model, sh, units, loss  # the last graph holds the backward hooks
    _assert_freed(ref)


def tensor_parallel(rank, world):
    from lab.hardware.tensor import ParallelMLP
    from lab.model.gpt import MLP

    torch.manual_seed(0)
    cfg = GPTConfig(vocab=64, d_model=32, n_layers=1, n_heads=2, max_seq=16, d_ff=64)
    mlp = MLP(cfg)
    x = torch.randn(3, 5, 32, requires_grad=True)
    y = mlp(x, lambda name, t: t)
    y.square().sum().backward()
    part = ParallelMLP(mlp, rank, world)
    x2 = x.detach().clone().requires_grad_(True)
    y2 = part(x2)
    y2.square().sum().backward()
    assert torch.allclose(y, y2, atol=1e-5)
    assert torch.allclose(x.grad, x2.grad, atol=1e-5)
