"""Exercise 06.2: the cost per task when a person handles what the agent gets wrong.

A ticket the agent does not solve still has to be handled: a person needs six minutes at 45 USD
per hour (assumptions of the report). Per model, from the recorded suite: the model cost per task,
the person cost per task, and the price per run at which the frontier model would cost as much per
task as its provider's small model:

    c_frontier + (1 - p_frontier) h = c_small + (1 - p_small) h
    c_frontier* = c_small + (p_frontier - p_small) h

with ``h`` the person's cost per ticket.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex02_cost_with_people.py
"""

from __future__ import annotations

from math import isclose

from lab.handover import examples as ex
from lab.handover.report import HOURLY_USD, MINUTES_PERSON


def main() -> None:
    h = MINUTES_PERSON / 60 * HOURLY_USD
    per_model = {}
    for _, model, _ in ex.MODELS:
        runs = ex.suite_runs(model)
        rate = sum(r.passed for r in runs) / len(runs)
        cost = sum(r.cost_usd for r in runs) / len(runs)
        per_model[model] = (rate, cost)
        total = cost + (1 - rate) * h
        print(
            f"{model:<22} pass@1 {rate:5.1%}  model {cost:.4f}  person {(1 - rate) * h:.3f}  total {total:.3f} USD"
        )
    print()
    for p in ex.PROVIDERS:
        (ps, cs), (pf, cf) = per_model[ex.SMALL[p]], per_model[ex.FRONTIER[p]]
        breakeven = cs + (pf - ps) * h
        print(f"{p:<10} {ex.FRONTIER[p]} costs {cf:.4f} per task; break-even price {breakeven:.4f}")
        assert isclose(breakeven + (1 - pf) * h, cs + (1 - ps) * h)
        assert (cf <= breakeven) == (cf + (1 - pf) * h <= cs + (1 - ps) * h)


if __name__ == "__main__":
    main()
