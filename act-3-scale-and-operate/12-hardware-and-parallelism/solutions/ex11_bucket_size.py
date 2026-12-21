"""Exercise 12.11: from which message size on does an all-reduce on 8 H100 pay more for bytes
than for latency, and what does that say about the size of a data-parallel bucket?

In the fitted ring model the latency term is ``2 (p - 1) alpha`` and the byte term
``2 (p - 1) / p * nbytes / beta``; they are equal at ``nbytes = p * alpha * beta``. With the
fit of lesson 12.11 that is about 11 MB at 8 GPUs. The measurement puts it somewhat higher: the
library's all-reduce reaches half of its largest bus bandwidth at 34 MB per GPU, and below a few
hundred KB every call costs about 40 microseconds whatever its size. A bucket of a few MB spends
most of its time on that fixed cost; PyTorch's default of 25 MB, which lesson 12.12 uses, sits
between the two estimates, and much larger buckets only delay the first exchange of the
backward pass.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex11_bucket_size.py
"""

from __future__ import annotations

from lab.hardware import collectives as C
from lab.hardware import examples as X

P = 8


def all_reduce() -> list[dict]:
    return [r for r in X.gpu("collectives")["rows"] if r["op"] == "all_reduce"]


def crossing(p: int = P) -> float:
    """The size at which the fitted model's byte term equals its latency term."""
    cost = C.fit_cost([r for r in all_reduce() if r["world"] > 1])
    return p * cost.alpha * cost.beta


def half_bandwidth(p: int = P) -> int:
    """The smallest measured size at which the bus bandwidth reaches half of its largest."""
    rows = sorted((r for r in all_reduce() if r["world"] == p), key=lambda r: r["bytes"])
    bw = [C.bus_bandwidth(r["bytes"], p, r["seconds"]) for r in rows]
    return next(r["bytes"] for r, b in zip(rows, bw) if b >= max(bw) / 2)


if __name__ == "__main__":
    n = crossing()
    print(f"fitted model, {P} GPUs: bytes cost more than latency above {n / 1e6:.1f} MB")
    h = half_bandwidth()
    print(f"measured: half of the largest bus bandwidth at {h / 1e6:.1f} MB per GPU")
    small = min((r for r in all_reduce() if r["world"] == P), key=lambda r: r["bytes"])
    print(f"smallest message ({small['bytes']} bytes): {small['seconds'] * 1e6:.0f} us per call")
    assert 1e6 < n < 1e8 and 1e6 < h < 1e8
