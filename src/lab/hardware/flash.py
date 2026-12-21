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
    raise NotImplementedError


def tiled_attention(q, k, v, causal: bool = True, block_q: int = 64, block_k: int = 64):
    """The online softmax over key blocks; returns the output and the log-sum-exp per query
    (which the backward pass needs instead of the probabilities)."""
    raise NotImplementedError


def io_bytes(
    batch: int, heads: int, seq: int, d: int, kind: str, block_q: int = 128, elt: int = 2
) -> float:
    """Main-memory traffic of one attention forward, counted per pass (a calculation).

    ``naive``: read Q and K, write S; read S, write P (the softmax); read P and V, write O; the
    score matrices in fp32. ``tiled``: Q and O once, K and V once per block of queries (a causal
    mask skips about half of them), and the log-sum-exp per query."""
    raise NotImplementedError


def attention_flops(batch: int, heads: int, seq: int, d: int, causal: bool = True) -> float:
    """``Q K^T`` and ``P V``: ``4 seq^2 d`` per head, half of it under a causal mask."""
    raise NotImplementedError
