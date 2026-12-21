"""Attention in tiles: the online softmax, and the memory traffic it saves (FlashAttention).

Naive attention writes the scores ``S = Q K^T`` (a ``seq x seq`` matrix per head) to main memory,
reads them back for the softmax, writes the probabilities, and reads them again for ``P V``. At
long sequences these four passes over ``seq^2`` numbers dominate the time, although the
arithmetic is the same. Tiled attention never writes ``S``: it loads one block of queries into
on-chip memory, streams the keys and values past it block by block, and keeps for every query a
running maximum ``m``, a running sum ``l`` and a running output ``o``. When a new block raises the
maximum, the old sum and output are rescaled by ``exp(m_old - m_new)``; at the end ``o / l`` is the
exact softmax-weighted sum. Nothing is approximated, only the order of the additions changes.

``tiled_attention`` is the algorithm in plain PyTorch, block by block, so that it can be read and
compared with ``naive_attention`` on a CPU. ``lab.hardware.kernels.flash_forward`` is the same loop as
a Triton kernel; ``io_bytes`` counts the main-memory traffic of both.
"""

from __future__ import annotations

import math

import torch


def naive_attention(q, k, v, causal: bool = True) -> torch.Tensor:
    """``softmax(Q K^T / sqrt(d)) V`` with the full score matrix; shapes ``(batch, heads, seq, d)``."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    acc = torch.promote_types(q.dtype, torch.float32)
    s = (q @ k.transpose(-1, -2)).to(acc) * scale
    if causal:
        n = q.shape[-2]
        s = s.masked_fill(
            torch.ones(n, n, dtype=torch.bool, device=q.device).triu(1), float("-inf")
        )
    return (torch.softmax(s, dim=-1) @ v.to(acc)).to(q.dtype)


def tiled_attention(q, k, v, causal: bool = True, block_q: int = 64, block_k: int = 64):
    """The online softmax over key blocks; returns the output and the log-sum-exp per query
    (which the backward pass needs instead of the probabilities)."""
    b, h, n, d = q.shape
    scale = 1.0 / math.sqrt(d)
    acc = torch.promote_types(q.dtype, torch.float32)  # running sums in fp32 (or wider)
    out = torch.empty(b, h, n, d, dtype=acc, device=q.device)
    lse = torch.empty(b, h, n, dtype=acc, device=q.device)
    for i in range(0, n, block_q):
        qi = q[:, :, i : i + block_q].to(acc) * scale
        rows = qi.shape[2]
        m = torch.full((b, h, rows), float("-inf"), dtype=acc, device=q.device)
        l = torch.zeros(b, h, rows, dtype=acc, device=q.device)  # noqa: E741
        o = torch.zeros(b, h, rows, d, dtype=acc, device=q.device)
        stop = min(n, i + block_q) if causal else n
        for j in range(0, stop, block_k):
            s = qi @ k[:, :, j : j + block_k].to(acc).transpose(-1, -2)
            if causal and j + block_k > i:  # the diagonal block: mask future keys
                qpos = torch.arange(i, i + rows, device=q.device)[:, None]
                kpos = torch.arange(j, j + s.shape[-1], device=q.device)[None, :]
                s = s.masked_fill(kpos > qpos, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1))
            alpha = torch.exp(m - m_new)  # rescales what was summed under the old maximum
            p = torch.exp(s - m_new[..., None])
            l = alpha * l + p.sum(-1)  # noqa: E741
            o = alpha[..., None] * o + p @ v[:, :, j : j + block_k].to(acc)
            m = m_new
        out[:, :, i : i + rows] = o / l[..., None]
        lse[:, :, i : i + rows] = m + torch.log(l)
    return out.to(q.dtype), lse


def io_bytes(
    batch: int, heads: int, seq: int, d: int, kind: str, block_q: int = 128, elt: int = 2
) -> float:
    """Main-memory traffic of one attention forward, counted per pass (a calculation).

    ``naive``: read Q and K, write S; read S, write P (the softmax); read P and V, write O; the
    score matrices in fp32. ``tiled``: Q and O once, K and V once per block of queries (a causal
    mask skips about half of them), and the log-sum-exp per query."""
    qkvo = 4 * batch * heads * seq * d * elt
    if kind == "naive":
        scores = batch * heads * seq * seq * 4  # fp32
        return qkvo + 4 * scores  # write S, read S, write P, read P
    if kind == "tiled":
        blocks = math.ceil(seq / block_q)
        kv_passes = (blocks + 1) / 2  # causal: block i reads i + 1 key blocks
        kv = 2 * batch * heads * seq * d * elt
        return 2 * batch * heads * seq * d * elt + kv_passes * kv + batch * heads * seq * 4
    raise ValueError(kind)


def attention_flops(batch: int, heads: int, seq: int, d: int, causal: bool = True) -> float:
    """``Q K^T`` and ``P V``: ``4 seq^2 d`` per head, half of it under a causal mask."""
    f = 4.0 * batch * heads * seq * seq * d
    return f / 2 if causal else f
