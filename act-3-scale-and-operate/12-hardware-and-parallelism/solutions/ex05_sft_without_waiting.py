"""Exercise 12.5: what MFU would chapter 10's SFT step reach if the GPU never waited?

The profiled step had 38,966 tokens and kept the GPU busy for 2.27 seconds of 6.75. Without the
waiting it would take those 2.27 seconds: 4 x 1.88 billion FLOPs per token over 2.27 seconds is
about 13 percent MFU, instead of 8 percent at the measured step time. Even then more than half
of the GPU's time is elementwise kernels and copies, not matrix products: the step does little
arithmetic per byte, because the LoRA matrices are tiny and every episode goes through alone.
Removing the waiting is worth a factor of about 1.6; the larger factor is batching the episodes.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex05_sft_without_waiting.py
"""

from __future__ import annotations

from lab.hardware import examples as X
from lab.hardware import monitor, roofline, specs


def without_waiting() -> dict:
    sft = X.gpu("sft")
    p = sft["profile"]
    flops = 4 * roofline.qwen35_2b().matmul_params  # forward and activation gradients
    peak = specs.ACCELERATORS["H100 80GB"].flops["bf16"]
    measured = monitor.mfu(flops, sum(sft["tokens"]) / 3, sum(sft["seconds"]) / 3, peak)
    busy = monitor.mfu(flops, p["tokens"], p["gpu_seconds"], peak)
    matmul = p["categories"]["matmul"] / p["gpu_seconds"]
    return {"measured": measured, "busy": busy, "matmul_share": matmul}


if __name__ == "__main__":
    r = without_waiting()
    print(f"MFU measured {r['measured']:.1%}, if the GPU never waited {r['busy']:.1%}")
    print(f"matrix products {r['matmul_share']:.0%} of the GPU's time")
    assert r["measured"] < r["busy"] < 0.2 and r["matmul_share"] < 0.5
