"""The lab's GPT computing a step of many sequences against a paged KV cache.

``lab.model.gpt.GPT`` keeps each sequence's keys and values as one tensor that grows by
concatenation, and runs a batch only when all its sequences have the same length. A serving
engine needs neither: the keys and values of every sequence live in one pool of slots, a
sequence's block table says which slots are its own, and one step computes the new tokens of
all sequences together, whatever their lengths, prompts and next tokens mixed.

``PagedGPT`` uses the weights of a ``GPT`` unchanged. A step:

1. puts the new tokens of all sequences into one flat batch, each with its own position, so that
   every matrix multiplication (projections, MLP, unembedding) runs once for all of them;
2. writes each new token's key and value into its slot of the pool;
3. computes attention per sequence over the slots of its block table: the decoding sequences
   (one new token each) in the groups of ``lab.serve.engine.decode_groups``, each padded to its
   width and batch bucket and masked, so that the GPU sees few distinct shapes; each prefill on
   its own;
4. returns the logits of each sequence's last new token, the only ones that pick a token.

Its outputs equal ``GPT.forward``'s up to rounding (``tests/test_serve.py``), for every
arrangement of blocks in the pool.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from lab.model.gpt import GPT, apply_rope
from lab.serve.engine import decode_groups


def _quiet(_name: str, x: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


_quiet.quiet = True


class PagedGPT:
    def __init__(self, model: GPT, num_blocks: int, block_size: int):
        raise NotImplementedError

    @property
    def bytes(self) -> int:
        raise NotImplementedError

    def _slots(self, blocks: Sequence[int], start: int, stop: int) -> list[int]:
        raise NotImplementedError

    def _table(
        self, block_lists: list[Sequence[int]], lengths: list[int], width: int = 0
    ) -> torch.Tensor:
        """Slots of positions 0 .. length - 1 of each sequence, padded with slot 0 to ``width``
        (default: the longest): ``(n, width)``, computed on the device from the block ids (one
        entry per block, not per token)."""
        raise NotImplementedError

    @torch.no_grad()
    def step(self, works: Sequence) -> torch.Tensor:
        """Logits ``(len(works), vocab)`` of the last new token of each ``Work``
        (``lab.serve.scheduler``): its sequence's tokens ``start`` to ``start + n``."""
        raise NotImplementedError
