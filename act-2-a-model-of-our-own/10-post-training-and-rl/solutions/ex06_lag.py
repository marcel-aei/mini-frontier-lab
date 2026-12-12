"""Exercise 10.6: how far does the policy move in 16 updates?

RESULT

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex06_lag.py
"""

from __future__ import annotations

import numpy as np

from lab.posttrain import examples as ex


def kl_per_step(run: str) -> list[tuple[int, float]]:
    """Growth of the KL from the start per update, between consecutive evaluations."""
    steps, kl = ex.curve(run, "kl_start")
    return [
        (int(s1), (k1 - k0) / (s1 - s0)) for s0, s1, k0, k1 in zip(steps, steps[1:], kl, kl[1:])
    ]


if __name__ == "__main__":
    for run in ("grpo", "grpo-stale16", "grpo-stale16-naive"):
        rates = kl_per_step(run)
        print(f"{run:19s}", " ".join(f"{s}:{16 * r:.4f}" for s, r in rates))
        print(
            f"{'':19s} mean KL growth per 16 updates {16 * np.mean([r for _, r in rates]):.4f} nats"
        )
