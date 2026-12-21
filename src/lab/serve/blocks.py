"""The KV cache in blocks: an allocator that hands out fixed-size blocks and shares full ones.

A sequence's keys and values do not need one contiguous slab of memory sized for the longest
sequence it could become. The cache is cut into blocks of ``block_size`` token slots; a sequence
holds a list of block ids, its block table, and takes a new block only when the last one is full.
At most ``block_size - 1`` slots of a sequence are ever empty, where a contiguous reservation
leaves empty everything between the sequence's length and the reserved maximum.

Blocks also make sharing cheap. The keys and values of a token depend only on the tokens before
it, so two sequences that start with the same tokens have the same blocks for that prefix. A
full block is identified by a hash of its tokens chained with the hash of the block before it
(``chain``); ``match`` finds the longest run of such blocks that is already in the cache and
hands them out again with a reference count. A block whose count drops to zero keeps its
content and its hash: it is reused by the next request with the same prefix, or evicted, least
recently used first, when a free block is needed.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence


def chain(tokens: Sequence[int], block_size: int, parent: int = 0) -> list[int]:
    """The hash of every full block of ``tokens``, each chained to the one before it."""
    raise NotImplementedError


class BlockAllocator:
    """``num_blocks`` blocks of ``block_size`` slots, with a prefix cache if ``share``."""

    def __init__(self, num_blocks: int, block_size: int, share: bool = False):
        raise NotImplementedError

    # --- counts --------------------------------------------------------------------------------
    @property
    def available(self) -> int:
        """Blocks that ``allocate`` can hand out now: free ones and evictable cached ones."""
        raise NotImplementedError

    @property
    def used(self) -> int:
        """Blocks referenced by at least one sequence."""
        raise NotImplementedError

    # --- allocation ----------------------------------------------------------------------------
    def allocate(self) -> int | None:
        raise NotImplementedError

    def release(self, blocks: Sequence[int]) -> None:
        """Drop one reference to each block; a full, hashed block stays cached for reuse."""
        raise NotImplementedError

    # --- sharing -------------------------------------------------------------------------------
    def match(self, hashes: Sequence[int]) -> list[int]:
        """The cached blocks of the longest prefix of ``hashes``, each referenced once more."""
        raise NotImplementedError

    def register(self, block: int, h: int) -> None:
        """Mark a block as full with content ``h``; a second block with the same content stays
        private (the first one is the one ``match`` returns)."""
        raise NotImplementedError
