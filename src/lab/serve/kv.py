"""How many sequences fit into a GPU's memory: the KV cache as the ceiling of the batch.

The weights take a fixed share of the memory; everything else holds the state of the sequences
being served. For a transformer that state is the keys and values of every token so far, in
every layer that attends to all earlier tokens. A model that replaces most of those layers by a
linear attention (the customer's Qwen3.5: 6 of 24 layers with full attention, 18 with a Gated
DeltaNet) keeps a fixed state per sequence in the others, whatever its length.

``bytes_per_sequence`` adds both for a sequence of ``tokens``; ``max_sequences`` divides the free
memory by it. With a contiguous reservation each sequence holds its longest possible length; in
blocks, only what it has, rounded up to a block (``lab.serve.blocks``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

GB = 1e9


def bytes_per_sequence(shape, tokens: float, block_size: int = 1) -> float:
    """Cache and state of one sequence of ``tokens`` (``lab.hardware.roofline.DecodeShape``),
    its tokens rounded up to whole blocks."""
    slots = math.ceil(tokens / block_size) * block_size
    return slots * shape.kv_bytes_per_token + shape.state_bytes


def free_bytes(acc, shape, reserve: float = 0.1) -> float:
    """Memory left for sequences after the weights, keeping ``reserve`` for activations."""
    return (1 - reserve) * acc.memory_gb * GB - shape.weight_bytes


def max_sequences(acc, shape, tokens: float, block_size: int = 1, reserve: float = 0.1) -> int:
    """Sequences of ``tokens`` each that fit at once (a calculation)."""
    return max(
        0, int(free_bytes(acc, shape, reserve) // bytes_per_sequence(shape, tokens, block_size))
    )


def concurrent_paged(acc, shape, lengths: Sequence[int], block_size: int = 16,
                     reserve: float = 0.1) -> float:  # fmt: skip
    """Mean number of sequences that fit when each holds blocks for its own length: the free
    memory over the mean bytes per sequence of ``lengths``."""
    mean = sum(bytes_per_sequence(shape, n, block_size) for n in lengths) / len(lengths)
    return free_bytes(acc, shape, reserve) / mean


def pool(acc, shape, block_size: int = 16, reserve: float = 0.1) -> tuple[int, int]:
    """The free memory as a pool of blocks of ``block_size`` tokens, and how many blocks the
    fixed state of one sequence takes in it (``lab.serve.scheduler.Scheduler.state_blocks``)."""
    per_block = block_size * shape.kv_bytes_per_token
    return int(free_bytes(acc, shape, reserve) // per_block), math.ceil(
        shape.state_bytes / per_block
    )
