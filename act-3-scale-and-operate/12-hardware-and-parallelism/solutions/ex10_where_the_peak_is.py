"""Exercise 12.10: where is the peak of a full fine-tuning step?

At 1,024 tokens the measured peak, 37.64 GB, is the step's states (fp32 weights, gradients and
two AdamW moments, 16 bytes per parameter, 30.11 GB) plus exactly 4 more bytes per parameter,
7.53 GB. That moment is the optimizer step, not the backward pass: PyTorch's AdamW updates all
parameters at once with its multi-tensor ("foreach") kernels and holds one fp32 temporary per
parameter while it does, after the activations are gone but with every gradient still there.
At 1,024 tokens this moment is higher than any moment of the backward pass; at 2,048 and 4,096
the backward pass is higher again (39.4 and 44.9 GB). A planner that adds the optimizer step as a
third moment gets the shortest case right; the fused or per-parameter AdamW avoids the temporary.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex10_where_the_peak_is.py
"""

from __future__ import annotations

from lab.hardware import examples as X
from lab.hardware import memory


def optimizer_moment(seq: int = 1024) -> dict:
    r = next(r for r in X.gpu("qwen-memory")["rows"] if r["method"] == "full" and r["seq"] == seq)
    plan = memory.finetune(r["params"], "full", seq, r["saved"] / seq, 1.0, 248_320)
    extra = r["peak"] - plan.states
    return {"peak": r["peak"], "states": plan.states, "extra_bytes_per_param": extra / r["params"]}


if __name__ == "__main__":
    r = optimizer_moment()
    print(f"peak {r['peak'] / 1e9:.2f} GB, states {r['states'] / 1e9:.2f} GB")
    print(f"the rest: {r['extra_bytes_per_param']:.2f} bytes per parameter")
    assert abs(r["extra_bytes_per_param"] - 4) < 0.05
