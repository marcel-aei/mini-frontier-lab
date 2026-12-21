"""Exercise 15.12: tokens per ticket as a canary's signal.

The mean looks promising, 65 percent more, and does no better than the stops at the step limit: a few
endless episodes make the standard deviation larger than the mean, and the number of requests
grows with its square. The calculation shows which way of reading the same tokens is worth it.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

from lab.infer import examples as X
from lab.ops import canary


def needed_mean(old: np.ndarray, new: np.ndarray, power: float = 0.8, alpha: float = 0.05) -> int:
    z = NormalDist().inv_cdf(1 - alpha) + NormalDist().inv_cdf(power)
    return math.ceil(z**2 * (old.var(ddof=1) + new.var(ddof=1)) / (new.mean() - old.mean()) ** 2)


if __name__ == "__main__":
    old, new = (np.array([e["output_tokens"] for e in X.episodes(f)], float)
                for f in ("bf16", "int4-gptq"))  # fmt: skip
    print(f"tokens per ticket: bf16 {old.mean():,.0f} (standard deviation {old.std():,.0f}), "
          f"int4 {new.mean():,.0f} ({new.std():,.0f})")  # fmt: skip
    stops = [np.mean([e["stopped"] == "max_steps" for e in X.episodes(f)])
             for f in ("bf16", "int4-gptq")]  # fmt: skip
    needs = {
        "mean tokens": needed_mean(old, new),
        "stopped at the limit": canary.needed(*stops),
    }
    for q in (0.5, 0.95, 0.99):
        limit = np.quantile(old, q)
        needs[f"more than {limit:,.0f} tokens"] = canary.needed(
            float((old > limit).mean()), float((new > limit).mean())
        )
    for name, n in needs.items():
        print(f"{name:24s} {n:7,d} tickets per version (calculation)")
    assert old.std() > old.mean() and new.std() > new.mean()
