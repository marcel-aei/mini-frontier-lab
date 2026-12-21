"""Two kernels written by hand in Triton: a fused RMSNorm and a FlashAttention forward pass.

Triton is a block programming language: a kernel describes what one *program* does with one
block of data (a row, a tile of queries), and the compiler maps the programs onto the GPU's
cores and their on-chip memory. It stands here as an example of the idea, which is older than any
one language: load a block into fast memory once, do every operation on it there, write the
result once.

``rmsnorm`` fuses what PyTorch runs as five kernels (square, mean, rsqrt, two multiplications),
each of which reads and writes the whole tensor; the fused kernel reads ``x`` once and writes ``y``
once. ``flash_forward`` is the loop of ``lab.hardware.flash.tiled_attention``: one program per block
of queries, the keys and values streamed past it, the running maximum and sum in registers.

Triton compiles for GPUs. On a CPU, ``TRITON_INTERPRET=1`` runs the same kernels in an
interpreter (slowly), which is how the tests check them against the reference without a GPU.
``available()`` says whether Triton is installed; nothing else in the course needs it.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # the CPU environment of the course: the kernels are not defined
    triton = None


def available() -> bool:
    return triton is not None


def rmsnorm_eager(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """RMSNorm as PyTorch runs it op by op (as in ``lab.model.gpt.RMSNorm``)."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w.float()).to(x.dtype)


def rmsnorm_bytes(rows: int, d: int, kind: str, elt: int = 2) -> float:
    """Main-memory traffic (a calculation). ``fused``: read x, write y. ``eager``: the cast to
    fp32, the square, the mean, the scaling and the weight each read and write the tensor in
    fp32, and the cast back writes it once more."""
    n = rows * d
    if kind == "fused":
        return 2 * n * elt + d * 4
    return n * (elt + 4) + 2 * n * 4 + n * 4 + 2 * (2 * n * 4) + n * (4 + elt)


if triton is not None:

    @triton.jit
    def _rmsnorm_kernel(X, W, Y, stride, D, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK)
        mask = cols < D
        x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
        r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / D + eps)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
        tl.store(Y + row * stride + cols, (x * r * w).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _flash_kernel(
        Q, K, V, O, L, scale, N, stride_bh, stride_n,  # noqa: E741
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, D: tl.constexpr,
    ):  # fmt: skip
        start_m = tl.program_id(0)
        bh = tl.program_id(1)
        rows = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
        dims = tl.arange(0, D)
        base = bh * stride_bh
        q = tl.load(
            Q + base + rows[:, None] * stride_n + dims[None, :], mask=rows[:, None] < N, other=0.0
        )
        m = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l = tl.zeros([BLOCK_M], tl.float32)  # noqa: E741
        acc = tl.zeros([BLOCK_M, D], tl.float32)
        log2e = 1.4426950408889634
        hi = tl.minimum((start_m + 1) * BLOCK_M, N)  # causal: no key after the block's last query
        for start_n in range(0, hi, BLOCK_N):
            cols = start_n + tl.arange(0, BLOCK_N)
            k = tl.load(
                K + base + cols[None, :] * stride_n + dims[:, None],
                mask=cols[None, :] < N,
                other=0.0,
            )
            s = tl.dot(q, k) * (scale * log2e)
            s = tl.where((rows[:, None] >= cols[None, :]) & (cols[None, :] < N), s, float("-inf"))
            m_new = tl.maximum(m, tl.max(s, axis=1))
            alpha = tl.math.exp2(m - m_new)
            p = tl.math.exp2(s - m_new[:, None])
            l = l * alpha + tl.sum(p, axis=1)  # noqa: E741
            v = tl.load(
                V + base + cols[:, None] * stride_n + dims[None, :],
                mask=cols[:, None] < N,
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m = m_new
        acc = acc / l[:, None]
        tl.store(
            O + base + rows[:, None] * stride_n + dims[None, :],
            acc.to(O.dtype.element_ty),
            mask=rows[:, None] < N,
        )
        tl.store(L + bh * N + rows, (m + tl.math.log2(l)) / log2e, mask=rows < N)


def rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """The fused kernel: one program per row of ``x`` (the last dimension is normalized)."""
    if triton is None:
        raise RuntimeError("Triton is not installed")
    x2 = x.reshape(-1, x.shape[-1]).contiguous()
    y = torch.empty_like(x2)
    d = x2.shape[1]
    _rmsnorm_kernel[(x2.shape[0],)](x2, w, y, x2.stride(0), d, eps, BLOCK=triton.next_power_of_2(d))
    return y.reshape(x.shape)


def flash_forward(q, k, v, block_m: int = 64, block_n: int = 64):
    """Causal attention of ``(batch, heads, seq, d)`` tensors with the tiled kernel; returns the
    output and the log-sum-exp per query, like ``lab.hardware.flash.tiled_attention``."""
    if triton is None:
        raise RuntimeError("Triton is not installed")
    b, h, n, d = q.shape
    q, k, v = (t.contiguous() for t in (q, k, v))
    o = torch.empty_like(q)
    lse = torch.empty(b * h, n, dtype=torch.float32, device=q.device)
    grid = (triton.cdiv(n, block_m), b * h)
    _flash_kernel[grid](q, k, v, o, lse, 1.0 / math.sqrt(d), n, n * d, d,
                        BLOCK_M=block_m, BLOCK_N=block_n, D=d)  # fmt: skip
    return o, lse.reshape(b, h, n)
