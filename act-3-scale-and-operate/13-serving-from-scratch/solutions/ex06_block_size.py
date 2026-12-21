"""Exercise 13.6: how many tokens does a sequence waste with blocks of 1, 16, 128 and 1,024
tokens, and how many d20 sequences fit on an L4 with each?

The waste is about half a block per sequence: 0, 7, 66 and 500 tokens on the customer's
recorded conversations. With blocks of 16 the L4 holds 64 d20 sequences, as many as with
blocks of one token; with blocks of 1,024 it holds 55. Engines still do not use blocks of one
token: every block is an entry in the block table that the attention kernel reads, and a kernel
that gathers single tokens from scattered addresses cannot read memory in long contiguous runs.
Blocks of 16 keep the waste below one percent and the reads contiguous.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex06_block_size.py
"""

from __future__ import annotations

import numpy as np

from lab.hardware import roofline, specs
from lab.pretrain.gpu import gpu_model
from lab.serve import kv, traffic


def block_sizes(sizes=(1, 16, 128, 1024)) -> dict[int, tuple[float, float]]:
    lengths = np.array([len(c.tokens) for convs in traffic.recorded().values() for c in convs])
    shape, acc = roofline.gpt_shape(gpu_model(20)), specs.ACCELERATORS["L4"]
    out = {}
    for b in sizes:
        waste = (np.ceil(lengths / b) * b - lengths).mean()
        out[b] = (waste, kv.concurrent_paged(acc, shape, lengths, b))
    return out


if __name__ == "__main__":
    rows = block_sizes()
    for b, (waste, fit) in rows.items():
        print(
            f"blocks of {b:5d}: {waste:6.1f} tokens wasted per sequence, {fit:5.1f} d20 sequences on an L4"
        )
    fits = [fit for _, fit in rows.values()]
    assert fits == sorted(fits, reverse=True)
    assert rows[16][1] > 0.99 * rows[1][1] and rows[1024][1] < 0.9 * rows[1][1]
