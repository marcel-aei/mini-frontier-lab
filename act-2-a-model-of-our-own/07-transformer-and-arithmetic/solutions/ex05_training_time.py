"""Exercise 07.5: from FLOPs to accelerator hours (a calculation).

A model of 400 million weights in matrix multiplications, trained on 4 billion tokens: the
weights cost ``6 N D`` FLOPs. With 20 layers, a width of 1,280 and a context of 2,048 tokens,
attention adds ``12 L d s D``. At 40 percent of an H100's 989 TFLOP/s in dense bf16, the time is
the FLOPs divided by the rate that is actually achieved.

The answer: about 6.7 H100-hours for the weights alone and 8.5 with attention, which adds about
a quarter. A forecast that leaves out attention is wrong by more than the utilization's own
uncertainty at this context, and by less at a short one.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex05_training_time.py
"""

from __future__ import annotations

PEAK = 989e12  # H100, dense bf16, FLOP/s
MFU = 0.40


def hours(flops: float) -> float:
    return flops / (PEAK * MFU) / 3600


def main() -> None:
    N, D, L, d, s = 400e6, 4e9, 20, 1280, 2048
    weights = 6 * N * D
    attention = 12 * L * d * s * D
    print(f"weights:   {weights:.2e} FLOPs, {hours(weights):.1f} H100-hours")
    print(f"attention: {attention:.2e} FLOPs, +{attention / weights:.0%}")
    print(
        f"total:     {weights + attention:.2e} FLOPs, {hours(weights + attention):.1f} H100-hours"
    )
    for ctx in (512, 2048, 8192):
        print(f"context {ctx:>5}: attention adds {12 * L * d * ctx / (6 * N):.0%}")
    assert 6 < hours(weights) < 7.5 and 8 < hours(weights + attention) < 9


if __name__ == "__main__":
    main()
