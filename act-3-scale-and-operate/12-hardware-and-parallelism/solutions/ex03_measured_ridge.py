"""Exercise 12.3: where does the skinny product leave the memory roof?

On the memory roof the product's time is the time to read the weights, the same at every batch.
It first takes more than 10 percent longer than at batch 1 at a batch of 256, whose intensity,
241 FLOPs per byte, is just below the measured ridge point of 261 (785 TFLOP/s over 3.01 TB/s):
the roofline predicts the turn within a factor of two of the batch. Between 256 and 2,048 the
product is in the bend, slower than either roof, and reaches the compute roof only at 4,096.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex03_measured_ridge.py
"""

from __future__ import annotations

from lab.hardware import examples as X


def measured_ridge() -> float:
    m = X.gpu("roofline")
    copy = max(r["bytes_per_s"] for r in m["copy"])
    best = max(r["flops_per_s"] for r in m["matmul"] if r["m"] == r["n"] == r["k"])
    return best / copy


def first_batch_off_the_memory_roof(tolerance: float = 1.1) -> dict:
    rows = [r for r in X.gpu("roofline")["matmul"] if r["n"] == r["k"] == 8192 and r["m"] < 8192]
    base = rows[0]["seconds"]
    return next(r for r in rows if r["seconds"] > tolerance * base)


if __name__ == "__main__":
    r = first_batch_off_the_memory_roof()
    ridge = measured_ridge()
    print(
        f"leaves the memory roof at batch {r['m']} ({r['intensity']:.0f} FLOPs per byte); measured ridge {ridge:.0f}"
    )
    assert 0.5 * ridge < r["intensity"] < 2 * ridge
