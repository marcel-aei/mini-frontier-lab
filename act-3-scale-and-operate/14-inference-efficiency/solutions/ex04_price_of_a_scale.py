"""Exercise 14.4: what finer groups cost in memory and bring in divergence.

A scale is a 16-bit number. One scale per row of 2,048 weights is almost free; one per 128 adds an
eighth of a bit per weight, one per 32 half a bit. The first step from rows to groups of 128
removes more divergence and costs a third as much memory: scales have falling returns.
"""

from __future__ import annotations

from itertools import pairwise

from lab.hardware import roofline
from lab.infer import checkpoint
from lab.infer import examples as X
from lab.infer.quant import Scheme

if __name__ == "__main__":
    shape, predictions = roofline.qwen35_2b(), X.gpu("quantize")["predictions"]
    rows = []
    for name, group in (("one scale per row", 0), ("groups of 128", 128), ("groups of 32", 32)):
        size = checkpoint.read_bytes(shape, Scheme("int4", bits=4, group=group)) / 1e6
        rows.append((name, size, predictions[f"int4, {name}"]["kl"]))
        print(f"{name:18s} {size:7.0f} MB read per step, KL {rows[-1][2]:.3f}")
    for (a, mb_a, kl_a), (b, mb_b, kl_b) in pairwise(rows):
        print(f"from {a} to {b}: {mb_b - mb_a:.0f} MB more, KL {kl_a - kl_b:.3f} less, "
              f"{(kl_a - kl_b) / (mb_b - mb_a) * 1000:.1f} per GB")  # fmt: skip
