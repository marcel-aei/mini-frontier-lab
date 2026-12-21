"""Exercise 12.7: what goes wrong without the rescaling?

Without ``alpha``, the sum and the output keep the exponentials of earlier blocks computed against
an older, smaller maximum, while later blocks are computed against the new one. The two parts are
on different scales, so the earlier keys get too much weight. A row is wrong whenever a later key
block raises its maximum; queries in the first block see only one key block (causal mask) and stay
exact, while later queries see more blocks and are hit more often. At 1,024 tokens most rows
change, and the largest error is of the order of the values themselves, not of rounding.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex07_no_rescaling.py
"""

from __future__ import annotations

import math

import torch

from lab.hardware import flash

N, BLOCK = 1024, 64


def without_rescaling(q, k, v, block: int = BLOCK) -> torch.Tensor:
    """``flash.tiled_attention`` with ``alpha`` fixed at 1."""
    b, h, n, d = q.shape
    out = torch.empty_like(q)
    for i in range(0, n, block):
        qi = q[:, :, i : i + block] / math.sqrt(d)
        rows = qi.shape[2]
        m = torch.full((b, h, rows), float("-inf"), dtype=q.dtype)
        l = torch.zeros(b, h, rows, dtype=q.dtype)  # noqa: E741
        o = torch.zeros(b, h, rows, d, dtype=q.dtype)
        for j in range(0, min(n, i + block), block):
            s = qi @ k[:, :, j : j + block].transpose(-1, -2)
            if j + block > i:
                qpos = torch.arange(i, i + rows)[:, None]
                kpos = torch.arange(j, j + s.shape[-1])[None, :]
                s = s.masked_fill(kpos > qpos, float("-inf"))
            m = torch.maximum(m, s.amax(-1))
            p = torch.exp(s - m[..., None])
            l = l + p.sum(-1)  # noqa: E741
            o = o + p @ v[:, :, j : j + block]
        out[:, :, i : i + rows] = o / l[..., None]
    return out


def errors(n: int = N) -> torch.Tensor:
    """Largest error per query position (over heads and the head dimension)."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 4, n, 64, dtype=torch.float64) * 2 for _ in range(3))
    truth = flash.naive_attention(q, k, v)
    return (without_rescaling(q, k, v) - truth).abs().amax(dim=(0, 1, 3))


if __name__ == "__main__":
    e = errors()
    wrong = (e > 1e-9).float().mean().item()
    print(f"rows changed: {wrong:.0%}; largest error {e.max().item():.2f}")
    for i in range(0, N, 256):
        print(f"queries {i:4d}-{i + 255:4d}: largest error {e[i : i + 256].max().item():.3f}")
    assert e[:BLOCK].max() < 1e-9  # one key block: nothing to rescale
    assert wrong > 0.5 and e.max() > 0.1
