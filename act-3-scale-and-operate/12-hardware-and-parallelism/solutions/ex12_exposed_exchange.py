"""Exercise 12.12: how long does the all-reduce of chapter 09's model's gradients take on 8 H100,
and how much of the measured cost of data parallelism does it explain?

The model has 478 million parameters; its gradients are fp32 (the weights are fp32 under bf16
autocast), 1.9 GB. The ring fitted in lesson 12.11 exchanges them in about 10 ms on 8 GPUs and
5.5 ms on 2. The measured step on 8 GPUs is 17 ms slower than on one when every bucket is sent
after the backward pass, and 16 ms slower when the buckets overlap it. Each number is the median
of ten steps of one run, so a difference of one or two milliseconds is not established: the
overlap hides at most a small part of the exchange here, not the whole of it. Both steps also
cost more than the exchange alone; copying the gradients into buckets and back, and the
all-reduce kernels taking compute units and memory bandwidth from the backward pass, are the
likely rest (not measured here). The exchange is about 4 percent of a 0.22-second step, so the
efficiency stays at 93 percent either way; it would matter for a smaller step or a slower link.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex12_exposed_exchange.py
"""

from __future__ import annotations

import torch

from lab.hardware import collectives as C
from lab.hardware import examples as X
from lab.model.gpt import GPT, GPTConfig


def gradient_bytes() -> int:
    """fp32 gradients of the model the run trained."""
    with torch.device("meta"):
        model = GPT(GPTConfig(**X.gpu("ddp")["model"]))
    return 4 * sum(p.numel() for p in model.parameters())


def exchange_seconds(p: int) -> float:
    rows = [r for r in X.gpu("collectives")["rows"] if r["op"] == "all_reduce" and r["world"] > 1]
    cost = C.fit_cost(rows)
    return C.ring_seconds(gradient_bytes(), p, cost.alpha, cost.beta)


def step(world: int, kind: str) -> float:
    return next(
        r["seconds"] for r in X.gpu("ddp")["rows"] if r["world"] == world and r["kind"] == kind
    )


if __name__ == "__main__":
    one = step(1, "torch")
    print(f"gradients: {gradient_bytes() / 1e9:.2f} GB; one GPU: {one * 1e3:.1f} ms per step")
    for p in (2, 4, 8):
        ex = exchange_seconds(p)
        late, over = step(p, "ours-no-overlap") - one, step(p, "ours") - one
        print(f"{p} GPUs: exchange {ex * 1e3:4.1f} ms (fitted); step +{late * 1e3:4.1f} ms after "
              f"the backward pass, +{over * 1e3:4.1f} ms overlapped")  # fmt: skip
    hidden = step(8, "ours-no-overlap") - step(8, "ours")
    assert 0 < hidden < exchange_seconds(8) < step(8, "ours-no-overlap") - one
