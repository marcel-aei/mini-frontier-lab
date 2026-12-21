"""Exercise 10.4: does the distance of the answers measure the forgetting?

No. The KL divergence of a run's answers from the base model's ranks the seven runs almost
independently of their loss on web text (rank correlation 0.14). Full fine-tuning moved its
answers furthest (5.47 nats per answer token) and forgot less than four of the LoRA runs (7.21
bits per token); rank 64 at 2e-3 broke the web text (12.52) with answers no further from the base
model than rank 4's (4.62 against 4.63). The KL is measured on the cards, the task the run was
trained on, and every run had to move its answers there to learn the format; how much the rest
of the model moved shows only on text the run never trained on. To watch forgetting, measure it
on held-out data of the kind the model should keep.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex04_kl_and_forgetting.py
"""

from __future__ import annotations

import numpy as np

from lab.posttrain import examples as ex

RUNS = ("lora-r1", "lora-r4", "lora-r16", "lora-r64", "lora-r16-lr0.001", "lora-r16-lr0.0003", "sft-anthropic")  # fmt: skip


def ranks(values) -> np.ndarray:
    return np.argsort(np.argsort(values))


def rank_correlation() -> tuple[list[tuple[str, float, float]], float]:
    """Per run: the KL of its answers from the base model and its web loss, and the Spearman
    correlation of the two."""
    rows = [(n, ex.final(n, "kl_start"), ex.final(n, "val_bits")) for n in RUNS]
    kl, web = [r[1] for r in rows], [r[2] for r in rows]
    return rows, float(np.corrcoef(ranks(kl), ranks(web))[0, 1])


if __name__ == "__main__":
    rows, rho = rank_correlation()
    for name, kl, web in sorted(rows, key=lambda r: r[1]):
        print(f"{name:18s} KL from base {kl:.2f}  web bits/token {web:5.2f}")
    print(f"rank correlation of the two: {rho:.2f}")
    furthest = max(rows, key=lambda r: r[1])
    assert furthest[0] == "sft-anthropic" and max(rows, key=lambda r: r[2])[0] == "lora-r64"
    assert abs(rho) < 0.5
