"""Exercise 13.8: with blocks of 16, 64 and 256 tokens, how many of the agent's shared tokens can
the prefix cache find, and what share of a mean first prompt is that?

Only full blocks are shared: the cache finds the shared tokens rounded down to a multiple of the
block size. Of the agent's 1,184 shared tokens it finds 1,184 with blocks of 16 (74 blocks
exactly), 1,152 with 64 and 1,024 with 256. Large blocks lose up to a block of every shared
prefix, which is one reason engines keep blocks small.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex08_block_match.py
"""

from __future__ import annotations

import numpy as np

from lab.serve import traffic


def found(sizes=(16, 64, 256)) -> tuple[int, float, dict[int, int]]:
    convs = traffic.recorded()["agent"]
    shared = traffic.shared_prefix(convs)
    first = float(np.mean([c.turns[0][0] for c in convs]))
    return shared, first, {b: shared // b * b for b in sizes}


if __name__ == "__main__":
    shared, first, rows = found()
    print(f"agent: {shared:,} tokens shared by every first prompt, mean first prompt {first:,.0f}")
    for b, n in rows.items():
        print(
            f"blocks of {b:3d}: the cache finds {n:,} tokens, {n / first:.0%} of a mean first prompt"
        )
    assert rows[16] >= rows[64] >= rows[256] and shared - rows[256] < 256
