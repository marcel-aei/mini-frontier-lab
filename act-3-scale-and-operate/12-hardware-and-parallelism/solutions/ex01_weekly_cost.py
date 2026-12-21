"""Exercise 12.1: what does the retraining cost in week 8 under two policies?

The flywheel adds 96 tasks per week. Retraining from scratch runs SFT and then GRPO on every task
collected so far: in week 8 that is 240 + 8 x 96 = 1,008 tasks, 94.79 USD, and the cost grows by
8.80 USD every week. Continuing last week's model on the week's 96 new tasks costs 8.80 USD every
week. Both are calculations from chapter 10's recorded seconds per GRPO task; whether continued
training keeps what the model learned in earlier weeks is a measurement this calculation does not
make.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex01_weekly_cost.py
"""

from __future__ import annotations

from lab.hardware import budget as B

WEEKS = 8


def weekly_cost(weeks: int = WEEKS) -> dict[str, list[float]]:
    r = B.retraining()
    return {policy: B.weekly(r, weeks, policy) for policy in ("from-scratch", "continue")}


if __name__ == "__main__":
    costs = weekly_cost()
    for policy, usd in costs.items():
        print(f"{policy:13s} " + " ".join(f"{x:6.2f}" for x in usd))
    scratch, cont = costs["from-scratch"], costs["continue"]
    assert scratch[-1] > 10 * cont[-1]
    assert abs((scratch[-1] - scratch[-2]) - cont[-1]) < 1e-9  # grows by one week of new tasks
