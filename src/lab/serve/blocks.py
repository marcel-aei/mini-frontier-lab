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
    out = []
    for i in range(len(tokens) // block_size):
        parent = hash((parent, tuple(tokens[i * block_size : (i + 1) * block_size])))
        out.append(parent)
    return out


class BlockAllocator:
    """``num_blocks`` blocks of ``block_size`` slots, with a prefix cache if ``share``."""

    def __init__(self, num_blocks: int, block_size: int, share: bool = False):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("need at least one block of at least one slot")
        self.num_blocks, self.block_size, self.share = num_blocks, block_size, share
        self.free: list[int] = list(range(num_blocks - 1, -1, -1))  # pop() gives block 0 first
        self.ref = [0] * num_blocks
        self.hash_of: dict[int, int] = {}  # block -> hash of its content (full blocks only)
        self.block_of: dict[int, int] = {}  # hash -> block
        self.cached: OrderedDict[int, None] = OrderedDict()  # unreferenced full blocks, LRU first
        self.hits = 0  # blocks handed out again by match
        self.evictions = 0

    # --- counts --------------------------------------------------------------------------------
    @property
    def available(self) -> int:
        """Blocks that ``allocate`` can hand out now: free ones and evictable cached ones."""
        return len(self.free) + len(self.cached)

    @property
    def used(self) -> int:
        """Blocks referenced by at least one sequence."""
        return self.num_blocks - self.available

    # --- allocation ----------------------------------------------------------------------------
    def allocate(self) -> int | None:
        if self.free:
            block = self.free.pop()
        elif self.cached:
            block, _ = self.cached.popitem(last=False)  # least recently used
            del self.block_of[self.hash_of.pop(block)]
            self.evictions += 1
        else:
            return None
        self.ref[block] = 1
        return block

    def release(self, blocks: Sequence[int]) -> None:
        """Drop one reference to each block; a full, hashed block stays cached for reuse."""
        for block in reversed(blocks):  # the tail first: it is the least likely to be shared
            self.ref[block] -= 1
            if self.ref[block] < 0:
                raise RuntimeError(f"block {block} released more often than taken")
            if self.ref[block] == 0:
                if block in self.hash_of:
                    self.cached[block] = None
                else:
                    self.free.append(block)

    # --- sharing -------------------------------------------------------------------------------
    def match(self, hashes: Sequence[int]) -> list[int]:
        """The cached blocks of the longest prefix of ``hashes``, each referenced once more."""
        if not self.share:
            return []
        out = []
        for h in hashes:
            block = self.block_of.get(h)
            if block is None:
                break
            if self.ref[block] == 0:
                del self.cached[block]
            self.ref[block] += 1
            out.append(block)
        self.hits += len(out)
        return out

    def register(self, block: int, h: int) -> None:
        """Mark a block as full with content ``h``; a second block with the same content stays
        private (the first one is the one ``match`` returns)."""
        if self.share and h not in self.block_of and block not in self.hash_of:
            self.block_of[h] = block
            self.hash_of[block] = h
