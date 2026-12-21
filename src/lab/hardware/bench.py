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
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def timed(fn: Callable[[], object], device: str, reps: int = 10, warmup: int = 3) -> float:
    """Median seconds of ``fn()`` over ``reps`` calls."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(reps):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def matmul(device: str, shapes, dtype=torch.bfloat16, reps: int = 10) -> list[dict]:
    """``(m x k) @ (k x n)`` at each shape: seconds, achieved FLOP/s and the shape's intensity."""
    rows = []
    fmt = {torch.bfloat16: "bf16", torch.float32: "fp32"}[dtype]
    for m, n, k in shapes:
        a = torch.randn(m, k, device=device, dtype=dtype)
        b = torch.randn(k, n, device=device, dtype=dtype)
        s = timed(lambda a=a, b=b: a @ b, device, reps)
        f, nb = matmul_flops(m, n, k), matmul_bytes(m, n, k, fmt)
        rows.append({"m": m, "n": n, "k": k, "fmt": fmt, "seconds": s, "flops_per_s": f / s,
                     "intensity": f / nb})  # fmt: skip
        del a, b
    return rows


def matmul_fp8(device: str, shapes, reps: int = 10) -> list[dict]:
    """The same in fp8 (e4m3) with one scale per tensor, through ``torch._scaled_mm``, which runs
    on GPUs with fp8 matrix units; the output is bf16."""
    rows = []
    for m, n, k in shapes:
        a = torch.randn(m, k, device=device).to(torch.float8_e4m3fn)
        b = torch.randn(n, k, device=device).to(torch.float8_e4m3fn).t()  # column-major
        one = torch.ones((), device=device)

        def run(a=a, b=b, one=one):
            return torch._scaled_mm(a, b, scale_a=one, scale_b=one, out_dtype=torch.bfloat16)

        s = timed(run, device, reps)
        f = matmul_flops(m, n, k)
        nb = m * k + k * n + 2 * m * n
        rows.append({"m": m, "n": n, "k": k, "fmt": "fp8", "seconds": s, "flops_per_s": f / s,
                     "intensity": f / nb})  # fmt: skip
    return rows


def copy(device: str, sizes_bytes, reps: int = 10) -> list[dict]:
    """A device-to-device copy of ``size`` bytes: it reads and writes each byte once."""
    rows = []
    for size in sizes_bytes:
        src = torch.empty(int(size) // 2, device=device, dtype=torch.bfloat16).normal_()
        dst = torch.empty_like(src)
        s = timed(lambda src=src, dst=dst: dst.copy_(src), device, reps)
        rows.append({"bytes": int(size), "seconds": s, "bytes_per_s": 2 * size / s})
        del src, dst
    return rows


def norm(device: str, shapes, reps: int = 10, compiled: bool = True) -> list[dict]:
    """RMSNorm of ``(rows, d)`` bf16 activations: PyTorch op by op, ``torch.compile`` (which
    fuses on its own) and the hand-written Triton kernel where Triton is installed."""
    out = []
    for rows, d in shapes:
        x = torch.randn(rows, d, device=device, dtype=torch.bfloat16)
        w = torch.randn(d, device=device, dtype=torch.bfloat16)
        variants = {"eager": lambda x=x, w=w: kernels.rmsnorm_eager(x, w)}
        if compiled:
            fused = torch.compile(kernels.rmsnorm_eager)
            variants["compiled"] = lambda x=x, w=w, f=fused: f(x, w)
        if kernels.available() and device.startswith("cuda"):
            variants["triton"] = lambda x=x, w=w: kernels.rmsnorm(x, w)
        for name, fn in variants.items():
            s = timed(fn, device, reps)
            kind = "eager" if name == "eager" else "fused"
            nb = kernels.rmsnorm_bytes(rows, d, kind)
            out.append({"rows": rows, "d": d, "kernel": name, "seconds": s,
                        "bytes": nb, "bytes_per_s": nb / s})  # fmt: skip
    return out


def attention(
    device: str, seqs, batch: int = 4, heads: int = 16, d: int = 128, reps: int = 5
) -> list[dict]:
    """Causal attention forward at each sequence length: the naive one (scores in memory), the
    hand-written tiled kernel, and PyTorch's fused kernel (``scaled_dot_product_attention``).
    The naive one is skipped where its score matrix would not fit."""
    out = []
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    for n in seqs:
        q, k, v = (torch.randn(batch, heads, n, d, device=device, dtype=dtype) for _ in range(3))
        ref = None
        variants: dict[str, Callable] = {}
        if batch * heads * n * n * 4 * 3 < 0.5 * _free(device):
            variants["naive"] = partial(flash.naive_attention, q, k, v)
            ref = flash.naive_attention(q, k, v).float()
        if kernels.available() and device.startswith("cuda"):
            variants["tiled"] = partial(_first, kernels.flash_forward, q, k, v)
        else:
            variants["tiled"] = partial(_first, flash.tiled_attention, q, k, v)
        variants["sdpa"] = partial(
            torch.nn.functional.scaled_dot_product_attention, q, k, v, is_causal=True
        )
        for name, fn in variants.items():
            s = timed(fn, device, reps, warmup=2)
            err = None if ref is None else float((fn().float() - ref).abs().max())
            kind = "naive" if name == "naive" else "tiled"
            out.append({"seq": n, "kernel": name, "seconds": s, "max_error": err,
                        "flops": flash.attention_flops(batch, heads, n, d),
                        "io_bytes": flash.io_bytes(batch, heads, n, d, kind, elt=BYTES["bf16"])})  # fmt: skip
        del q, k, v, ref
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return out


def _first(fn, *args):
    return fn(*args)[0]


def _free(device: str) -> float:
    if device.startswith("cuda"):
        return torch.cuda.mem_get_info()[0]
    return 2e9  # a CPU: keep the naive matrix small
