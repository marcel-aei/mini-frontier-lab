"""Exercise 10.10: how far does the policy move in 16 updates?

Very little. Between evaluations, the KL from the start of the synchronous GRPO run grows by
about 0.006 nats per answer token per 16 updates on average, and the steps are noisy enough to
be negative (the KL from the start is a distance from one point, not the length of the path,
and the policy partly walks back). The naive run 16 updates behind grows at the same rate, about
0.006; the corrected one at about 0.002, the slowest of the three: its clip holds a step back
whenever the sampler is far behind. Sixteen updates of lag matter when one update moves the
policy far, at a high learning rate or early in a run, and that is where a lab measures it
before it trusts an asynchronous loop.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex10_lag.py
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
