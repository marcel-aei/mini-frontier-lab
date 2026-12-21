"""Exercise 13.10: at the customer's load in its peak hour, how many requests of each class are
in flight, and how much of the H100's memory for Qwen do they take?

Little's law gives the number in flight from the arrivals per second of ``lab.serve.traffic.day``
and the mean latency of the simulated run at the customer's load. Each sequence in flight holds
its blocks and Qwen's fixed state (``lab.serve.kv.bytes_per_sequence``), at its class's mean
recorded length. At the customer's load about two sequences are in flight, 0.2 percent of the
free memory (lesson 13.6): on an H100 the customer's model is limited by its steps, not its cache.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex10_in_flight.py
"""

from __future__ import annotations

import numpy as np

from lab.hardware import roofline, specs
from lab.serve import examples as X
from lab.serve import kv, traffic


def in_flight(scale: int = 1) -> dict[str, tuple[float, float]]:
    """(requests in flight, bytes they hold) per class."""
    hours = X.simulations()["window_hours"]
    reqs = traffic.day(seed=0, scale=scale, hours=hours)
    seconds = (hours[1] - hours[0]) * 3600
    mean = X.run_summary(f"qwen-x{scale}")["mean_latency"]
    shape, out = roofline.qwen35_2b(), {}
    for c in traffic.CLASSES:
        lam = sum(r.cls == c for r in reqs) / seconds
        length = np.mean([len(conv.tokens) for conv in traffic.recorded()[c]])
        n = lam * mean[c]
        out[c] = (n, n * kv.bytes_per_sequence(shape, length, 16))
    return out


if __name__ == "__main__":
    rows = in_flight()
    free = kv.free_bytes(specs.ACCELERATORS["H100 80GB"], roofline.qwen35_2b())
    for c, (n, b) in rows.items():
        print(f"{c:5s} {n:6.1f} in flight, {b / 1e9:5.2f} GB")
    total = sum(b for _, b in rows.values())
    print(
        f"together {sum(n for n, _ in rows.values()):.1f} sequences, {total / 1e9:.2f} GB of {free / 1e9:.1f} GB free ({total / free:.1%})"
    )
    assert total < free
