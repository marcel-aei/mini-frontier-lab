"""Exercise 12.9: how many gradient entries vanish in e5m2?

e5m2 reaches down to about 1.5e-5 (its smallest subnormal), far below e4m3, which is why fp8
recipes use it for gradients. On base-s0's final weights and one batch of 16 x 256 training
tokens, 1.4 percent of the block weights' nonzero gradient entries lie below e5m2's range and
become zero without a scale, so the update loses them; with one scale per tensor, which moves
the largest entry to the top of the format, fewer than one in 100,000 vanish. The loss here is
a mean over 4,096 tokens; a sum, or a smaller model's larger gradients, would move the share.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex09_gradient_underflow.py
"""

from __future__ import annotations

import torch

from lab.hardware import fp8
from lab.pretrain import data
from lab.pretrain import examples as P


def gradient_underflow() -> tuple[float, float]:
    """Share of nonzero gradient entries of the block weights that e5m2 rounds to zero, without
    and with a scale per tensor."""
    rec = P.record("base-s0")
    model = rec.model()
    batch, seq = rec.config["batch"], rec.config["model"]["max_seq"]
    tokens = torch.from_numpy(data.head_tokens()[: batch * seq + 1].astype("int64"))
    x, y = tokens[:-1].view(batch, seq), tokens[1:].view(batch, seq)
    loss = torch.nn.functional.cross_entropy(model(x).logits.flatten(0, 1), y.flatten())
    loss.backward()
    grads = [
        p.grad.flatten()
        for n, p in model.named_parameters()
        if n.startswith("blocks") and p.ndim == 2
    ]
    raw = sum(fp8.underflow(g, fp8.E5M2, False) * (g != 0).sum().item() for g in grads)
    scaled = sum(fp8.underflow(g, fp8.E5M2, True) * (g != 0).sum().item() for g in grads)
    total = sum((g != 0).sum().item() for g in grads)
    return raw / total, scaled / total


if __name__ == "__main__":
    raw, scaled = gradient_underflow()
    print(
        f"gradient entries that become zero in e5m2: without scale {raw:.1%}, with scale {scaled:.3%}"
    )
    assert raw > 10 * scaled
