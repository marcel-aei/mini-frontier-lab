"""Exercise 07.3: the training memory of the documents model at a longer context.

Forecast weights, gradients, AdamW state and activations for 8 sequences of 512 bytes, check the
forecast against the measurement, and say which part dominates. Then double the context: by
what factor do the activations grow, and why more than two?

The exercise asks for the factor first. The answer: 2.84, not 2 and not 4. Everything kept per
token doubles; the attention pattern and its mask, kept per pair of positions, quadruple; at
512 bytes they are about two fifths of the activations, so the total lands in between.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex03_training_memory.py
"""

from __future__ import annotations

from dataclasses import replace

import torch

from lab.model import examples as ex
from lab.model.count import activation_bytes, measure_activation_bytes, state_bytes
from lab.model.gpt import GPT

MIB = 2**20


def main() -> None:
    cfg = replace(ex.docs_model()[0].cfg, max_seq=1024)
    state = state_bytes(cfg)
    act = activation_bytes(cfg, 8, 512)
    torch.manual_seed(0)
    x, y = torch.randint(0, 256, (8, 512)), torch.randint(0, 256, (8, 512))
    measured = measure_activation_bytes(GPT(cfg), x, y)
    for name, n in {**state, "activations": act}.items():
        print(f"{name:<12}{n / MIB:>8.1f} MiB")
    print(f"activations measured: {measured / MIB:.1f} MiB")
    assert measured == act
    assert act > 10 * sum(state.values())  # at this size the activations dominate

    growth = activation_bytes(cfg, 8, 1024) / act
    print(f"twice the context: activations x {growth:.2f} (the attention pattern grows with seq^2)")
    assert 2 < growth < 4


if __name__ == "__main__":
    main()
