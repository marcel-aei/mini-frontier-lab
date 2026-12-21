"""Exercise 12.14: from what size on does ZeRO-3 on 8 H100 stop being enough?

Full fine-tuning with AdamW keeps 18 bytes per parameter (fp32 weights, bf16 casts, fp32 gradients
and two moments). ZeRO-3 shards all of them over the 8 GPUs, 2.25 bytes per parameter on each;
the activations stay each GPU's own. Scaling Qwen3.5-2B's width (24 layers, the parameters grow
with the square of the width) with one sequence of 4,096 tokens per GPU and activation
checkpointing (lesson 12.10: about ``4 d`` bytes per token and layer), the plan passes 90 percent of
80 GB just above a width of 8,192, about 30 billion parameters. Beyond that, data parallelism
cannot hold the model however it is sharded, and tensor or pipeline parallelism has to split it.
A calculation: it leaves out the blocks ZeRO-3 gathers while it computes them, the logits and the
memory the allocator fragments, so the real limit is lower.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex14_when_zero_is_not_enough.py
"""

from __future__ import annotations

from lab.hardware import memory
from lab.hardware import roofline as R

GPUS, LAYERS, TOKENS, LIMIT = 8, 24, 4096, 0.9 * 80e9


def params(width: int) -> float:
    """Qwen3.5-2B's matrix parameters, scaled with the square of the width (an approximation)."""
    return R.qwen35_2b().matmul_params * (width / 2048) ** 2


def per_gpu(width: int) -> float:
    plan = memory.finetune(params(width), "full", TOKENS, act_per_token=4 * width * LAYERS)
    return memory.zero(plan, GPUS, stage=3).peak


def largest_width() -> int:
    width = 2048
    while per_gpu(width + 256) <= LIMIT:
        width += 256
    return width


if __name__ == "__main__":
    for w in (2048, 4096, 8192):
        print(
            f"width {w:5d}: {params(w) / 1e9:5.1f} B parameters, {per_gpu(w) / 1e9:5.1f} GB per GPU"
        )
    w = largest_width()
    print(f"largest width that fits: {w}, {params(w) / 1e9:.0f} B parameters")
    assert 20e9 < params(w) < 40e9
