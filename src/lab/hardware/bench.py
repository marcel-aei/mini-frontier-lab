"""Measurements of the kernels that ``lab.hardware.roofline`` bounds: matrix multiplications,
copies, a normalization, attention. Each function returns rows of plain numbers that the GPU run
of chapter 12 (``scripts/hardware_gpu.py``) writes to ``data/fixtures/12/gpu``; on a CPU the same
functions run at small sizes, which is how the tests check them.

Timing on a GPU: kernels are launched asynchronously, so a timer must wait for them. ``timed``
synchronizes before and after, repeats the call, and keeps the median, after warm-up calls that
absorb compilation and the allocator's first requests.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from functools import partial

import torch

from lab.hardware import flash, kernels
from lab.hardware.roofline import BYTES, matmul_bytes, matmul_flops


def sync(device: str) -> None:
    raise NotImplementedError


def timed(fn: Callable[[], object], device: str, reps: int = 10, warmup: int = 3) -> float:
    """Median seconds of ``fn()`` over ``reps`` calls."""
    raise NotImplementedError


def matmul(device: str, shapes, dtype=torch.bfloat16, reps: int = 10) -> list[dict]:
    """``(m x k) @ (k x n)`` at each shape: seconds, achieved FLOP/s and the shape's intensity."""
    raise NotImplementedError


def matmul_fp8(device: str, shapes, reps: int = 10) -> list[dict]:
    """The same in fp8 (e4m3) with one scale per tensor, through ``torch._scaled_mm``, which runs
    on GPUs with fp8 matrix units; the output is bf16."""
    raise NotImplementedError


def copy(device: str, sizes_bytes, reps: int = 10) -> list[dict]:
    """A device-to-device copy of ``size`` bytes: it reads and writes each byte once."""
    raise NotImplementedError


def norm(device: str, shapes, reps: int = 10, compiled: bool = True) -> list[dict]:
    """RMSNorm of ``(rows, d)`` bf16 activations: PyTorch op by op, ``torch.compile`` (which
    fuses on its own) and the hand-written Triton kernel where Triton is installed."""
    raise NotImplementedError


def attention(
    device: str, seqs, batch: int = 4, heads: int = 16, d: int = 128, reps: int = 5
) -> list[dict]:
    """Causal attention forward at each sequence length: the naive one (scores in memory), the
    hand-written tiled kernel, and PyTorch's fused kernel (``scaled_dot_product_attention``).
    The naive one is skipped where its score matrix would not fit."""
    raise NotImplementedError


def _first(fn, *args):
    raise NotImplementedError


def _free(device: str) -> float:
    raise NotImplementedError
