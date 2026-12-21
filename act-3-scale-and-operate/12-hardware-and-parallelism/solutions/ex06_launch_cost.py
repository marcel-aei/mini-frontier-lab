"""Exercise 12.6: how much of the small fused kernel's time is a fixed cost?

At 1,024 rows of 2,048 the fused RMSNorm moves 8.4 MB, which at the copy's 3.01 TB/s takes about
3 microseconds; it took 32.5. The smallest time of any kernel in lesson 12.3 is a copy of 1 MB,
11.5 microseconds, nearly all of it fixed cost. A Triton kernel called from Python pays more than
that (its launcher checks and packs the arguments in Python): about 30 of the 32.5 microseconds are
not traffic. ``torch.compile``'s kernel pays the same. Batching more rows into one call, or
capturing the step's kernels in a CUDA graph, removes this cost; fusing alone does not.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex06_launch_cost.py
"""

from __future__ import annotations

from lab.hardware import examples as X


def launch_cost() -> dict[str, float]:
    copy = X.gpu("roofline")["copy"]
    bandwidth = max(r["bytes_per_s"] for r in copy)
    small = next(
        r for r in X.gpu("kernels")["norm"] if r["rows"] == 1024 and r["kernel"] == "triton"
    )
    traffic = small["bytes"] / bandwidth
    return {
        "smallest kernel in 12.3": min(r["seconds"] for r in copy),
        "fused at 1,024 rows": small["seconds"],
        "its traffic at the copy's bandwidth": traffic,
        "fixed part": small["seconds"] - traffic,
    }


if __name__ == "__main__":
    c = launch_cost()
    for k, v in c.items():
        print(f"{k:38s} {v * 1e6:6.1f} us")
    assert c["fixed part"] > 0.8 * c["fused at 1,024 rows"]
