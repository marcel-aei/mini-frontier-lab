"""Collectives from point-to-point messages: the ring, and what a collective costs.

When several GPUs train one model, they exchange whole tensors: the gradients are summed over
all of them (*all-reduce*), each keeps only its part of a sum (*reduce-scatter*), or each
collects everyone's part (*all-gather*). An all-reduce is a reduce-scatter followed by an
all-gather.

In a ring of ``p`` ranks, each rank sends only to its right neighbour and receives only from its
left one. The tensor is cut into ``p`` chunks. In each of ``p - 1`` steps of the reduce-scatter a
rank passes one chunk on and adds the chunk it receives to its own; afterwards rank ``r`` holds
the full sum of chunk ``r + 1``. The all-gather passes the finished chunks around once more. Each
rank sends ``2 (p - 1) / p`` times the tensor's size in total, independent of ``p`` for large ``p``,
which is why the ring's time hardly grows with the number of GPUs:

    t = 2 (p - 1) alpha + 2 (p - 1) / p * n / beta

with ``alpha`` the latency of one message and ``beta`` the bandwidth of one link. ``fit_cost``
estimates both from measurements. The functions run on any ``torch.distributed`` backend: gloo
on CPU processes in the tests, NCCL on GPUs (which has faster built-in versions; the lesson
compares them).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist


def _exchange(send: torch.Tensor, recv: torch.Tensor, right: int, left: int, group=None) -> None:
    raise NotImplementedError


def _ranks(group) -> tuple[int, int]:
    raise NotImplementedError


def _peer(group, r: int) -> int:
    raise NotImplementedError


def ring_reduce_scatter(x: torch.Tensor, group=None) -> torch.Tensor:
    """Sum ``x`` (1-D, length divisible by the world size) over the ranks; returns this rank's
    chunk of the sum: chunk ``rank`` (the chunks are renumbered so that rank r ends with chunk r)."""
    raise NotImplementedError


def ring_all_gather(chunk: torch.Tensor, group=None) -> torch.Tensor:
    """Every rank's ``chunk``, concatenated in rank order, on every rank."""
    raise NotImplementedError


def ring_all_reduce(x: torch.Tensor, group=None) -> torch.Tensor:
    """The sum of ``x`` over the ranks, on every rank: reduce-scatter, then all-gather. Pads
    ``x`` to a multiple of the world size."""
    raise NotImplementedError


def ring_seconds(nbytes: float, p: int, alpha: float, beta: float) -> float:
    """The cost model of the ring all-reduce (a calculation)."""
    raise NotImplementedError


def bus_bandwidth(nbytes: float, p: int, seconds: float) -> float:
    """What each link carried per second: the ring moves ``2 (p - 1) / p`` of the tensor over
    every link, so this number is comparable across ``p`` and with a link's datasheet."""
    raise NotImplementedError


@dataclass(frozen=True)
class Cost:
    alpha: float  # seconds per message
    beta: float  # bytes per second per link


def fit_cost(rows: list[dict]) -> Cost:
    """Least squares of the measured all-reduce times on the model's two terms; ``rows`` have
    ``bytes``, ``world`` and ``seconds``."""
    raise NotImplementedError
