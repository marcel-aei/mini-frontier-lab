"""Exercise 11.7: what does a request cost if the slower evaluation's seconds are the true ones?

Lesson 10.14 calculated 0.058 USD per episode from an evaluation that took 5,890 seconds; the
evaluation of lesson 11.6, the same model on the same machine type, took 9,207. With its cost per
episode, the customer's model costs 0.090 USD per episode instead of 0.058, and a request at the
threshold of 0.8 costs 0.027 USD instead of 0.018 (the API alone: 0.003). The router's choice of
requests does not move, so the break-even stays at 0.0012 USD per episode: serving would have to
get about 75 times cheaper instead of 48, and the conclusion of lesson 11.7 holds either way. Both numbers are
calculations; the difference between them is the uncertainty of the calculation itself.

    uv run python act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/solutions/ex07_serving_cost.py
"""

from __future__ import annotations

import numpy as np

from lab.decision import examples as X
from lab.decision import router as R
from lab.posttrain import examples as P

THRESHOLD = 0.8


def serving_cost(threshold: float = THRESHOLD) -> dict[str, float]:
    """Cost per request at the threshold with each evaluation's seconds, and the factor to break even."""
    t = X.router_table("GRPO")
    p = X.router_probabilities(t)
    sent = p >= threshold
    out = {"break_even": R.break_even(p, t.api_usd, threshold)}
    for name, traced in (("lesson 10.14", False), ("lesson 11.6", True)):
        own = P.usd_per_episode("GRPO", traced)
        out[f"{name} per episode"] = own
        out[f"{name} per request"] = float(np.where(sent, own, t.api_usd).mean())
        out[f"{name} factor"] = own / out["break_even"]
    return out


if __name__ == "__main__":
    c = serving_cost()
    for key, value in c.items():
        print(f"{key:26s} {value:.4f}")
    assert c["lesson 11.6 per episode"] > c["lesson 10.14 per episode"]
    assert c["lesson 11.6 factor"] > c["lesson 10.14 factor"] > 1
