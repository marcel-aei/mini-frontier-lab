"""Exercise 12.13: how deep can the model of lesson 12.13 grow before one training step no longer
fits on an H100, with every state on every GPU and with ZeRO-3 on eight?

The planner gives the peak of one step with 4 x 2,048 tokens per GPU and AdamW; the run measured
about 10 percent above the plan for both, so the plan is raised by that much. The width stays at
1,664, the depth grows. With every state on every GPU the step fits up to 50 layers, 1.8
billion parameters. ZeRO-3 on eight GPUs takes it to 72 layers, 2.5 billion: not eight
times as large, because each layer also adds about 0.9 GiB of activations per GPU, which no stage
of ZeRO shards. Activation checkpointing (lesson 12.10) is what
moves that limit. A calculation from the planner, with the measured excess.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex13_largest_model.py
"""

from __future__ import annotations

import dataclasses

import torch

from lab.hardware import examples as X
from lab.hardware import memory
from lab.model.gpt import GPT, GPTConfig

LIMIT, EXCESS, GPUS = 80e9, 1.1, 8  # an H100's bytes; the measured excess over the plan


def config(layers: int) -> GPTConfig:
    return dataclasses.replace(GPTConfig(**X.gpu("zero")["model"]), n_layers=layers)


def peak(layers: int, zero3: bool) -> float:
    plan = memory.gpt_step(config(layers), 4, 2048, "adamw")
    return EXCESS * (memory.zero(plan, GPUS, 3) if zero3 else plan).peak


def deepest(zero3: bool) -> int:
    layers = 1
    while peak(layers + 1, zero3) <= LIMIT:
        layers += 1
    return layers


def params(layers: int) -> int:
    with torch.device("meta"):
        return sum(p.numel() for p in GPT(config(layers)).parameters())


if __name__ == "__main__":
    for zero3 in (False, True):
        n = deepest(zero3)
        name = f"ZeRO-3 on {GPUS} GPUs" if zero3 else "every state on every GPU"
        print(
            f"{name:25s}: {n} layers, {params(n) / 1e9:.2f} B parameters, {peak(n, zero3) / 1e9:.0f} GB"
        )
    assert 40 <= deepest(False) < deepest(True) < 2 * deepest(False)
