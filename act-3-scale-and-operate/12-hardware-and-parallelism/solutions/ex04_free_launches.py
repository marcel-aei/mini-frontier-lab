"""Exercise 12.4: how fast would decode be if launching kernels cost nothing?

Without the launches a step at batch 32 takes the GPU's busy time from the profile, 6.4 ms
instead of 31: about 5,000 tokens per second instead of about 1,000, 4.8 times more. The
roofline's bound at the same shape is 1.7 ms, about 18,400 tokens per second, so the step would
still be 3.7 times the bound: half the kernels' own time is small elementwise kernels between the
matrix products, which read and write the activations again and again. Removing the launches is
the first factor (a CUDA graph), fusing the elementwise kernels the second (lesson 12.6).

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex04_free_launches.py
"""

from __future__ import annotations

from lab.hardware import examples as X
from lab.hardware import roofline, specs


def without_launches() -> dict:
    d = X.gpu("decode")
    p = d["profile"]
    batch, context = p["batch"], p["context"]
    measured = next(r["seconds"] for r in d["rows"]
                    if r["path"] == "forward" and r["batch"] == batch and r["context"] == context)  # fmt: skip
    busy = p["gpu_seconds"] / p["steps"]
    bound = roofline.decode_step(
        specs.ACCELERATORS["H100 80GB"], roofline.qwen35_2b(), batch, context
    )
    return {"batch": batch, "measured": batch / measured, "busy": batch / busy,
            "bound": bound.tokens_per_second}  # fmt: skip


if __name__ == "__main__":
    r = without_launches()
    print(
        f"batch {r['batch']}: measured {r['measured']:,.0f} tokens per second, without launches {r['busy']:,.0f}, bound {r['bound']:,.0f}"
    )
    print(
        f"gain {r['busy'] / r['measured']:.1f}x, still {r['bound'] / r['busy']:.1f}x below the bound"
    )
    assert r["measured"] < r["busy"] < r["bound"]
