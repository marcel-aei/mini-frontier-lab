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
    raise NotImplementedError


def _entry(rank, fn, world, path, args):
    raise NotImplementedError


def _close(a, b, tol: float) -> None:
    raise NotImplementedError


def collectives(rank, world):
    raise NotImplementedError


def reference_losses(steps: int, batch: torch.Tensor, targets: torch.Tensor) -> list[float]:
    raise NotImplementedError


def data():
    raise NotImplementedError


def data_parallel(rank, world, overlap, expected):
    raise NotImplementedError


def _closed(model, wrapper):
    """Remove the wrapper's hooks; a weak reference to the model, to see that it can go."""
    raise NotImplementedError


def _assert_freed(ref) -> None:
    """Without the hooks, autograd keeps nothing that reaches the model."""
    raise NotImplementedError


def sharded(rank, world, ring, expected):
    raise NotImplementedError


def tensor_parallel(rank, world):
    raise NotImplementedError
