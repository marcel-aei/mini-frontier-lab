"""Exercise 13.13: price decode steps of 8, 32 and 128 decoders with width buckets of factor 1.5,
2 and 3, and with one padded rectangle, using the fitted model's terms per padded token and per
group.

A finer bucket pads less but makes more groups, and every group costs one more pass through the
attention: about 2 ms on the H100, mostly kernel launches. For 8 and 32 decoders that is more
than the padding it saves, and one rectangle is the cheapest; for 128 decoders one rectangle
reads the longest decoder's length 128 times, and the buckets win. The engine buckets anyway,
because the buckets make the shapes repeat, which is what lets a library cache its plans, and
because they bound the worst step: the cost of a rectangle grows with the longest decoder.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex13_bucket_factor.py
"""

from __future__ import annotations

import random

import numpy as np

from lab.serve import engine, traffic
from lab.serve import examples as X


def batches(n: int = 200, size: int = 32, seed: int = 13) -> list[list[int]]:
    """Decoders somewhere inside the customer's recorded conversations."""
    lengths = [len(c.tokens) for cs in traffic.recorded().values() for c in cs]
    rng = random.Random(seed)
    return [[rng.randint(1, rng.choice(lengths)) for _ in range(size)] for _ in range(n)]


def cost_ms(factor: float | None, size: int) -> float:
    """Mean milliseconds of padding and groups per step; ``None`` is one rectangle."""
    model = X.engine_steptime()
    old = engine.WIDTHS
    if factor is not None:
        engine.WIDTHS = tuple(
            sorted({256 * round(factor**k) for k in range(40) if factor**k < 200})
        )
    try:
        out = []
        for b in batches(size=size):
            if factor is None:
                padded, groups = len(b) * max(b), 1
            else:
                gs = engine.decode_groups(b)
                padded, groups = sum(pb * w for _, pb, w in gs), len(gs)
            out.append(model.per_padded * padded + model.per_group * groups)
    finally:
        engine.WIDTHS = old
    return float(np.mean(out)) * 1000


if __name__ == "__main__":
    costs = {(f, n): cost_ms(f, n) for n in (8, 32, 128) for f in (1.5, 2.0, 3.0, None)}
    for (f, n), c in costs.items():
        name = "one rectangle" if f is None else f"factor {f}"
        print(f"{n:4d} decoders, {name:14s} {c:6.2f} ms of padding and groups per step")
    assert costs[None, 8] < costs[1.5, 8] and costs[None, 32] < costs[1.5, 32]
    assert costs[1.5, 128] < costs[None, 128]
