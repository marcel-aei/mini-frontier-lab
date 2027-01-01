"""Exercise 16.2: more batches or more trials, for a fixed amount of money.

The best number of trials does not depend on the budget. It is the root of two ratios: what a new
batch costs in runs, and how much of the scatter comes from trying again. Where batches cost
nothing, one trial each is best, and a second one only serves questions about repeatability.
"""

from __future__ import annotations

import math

from lab.improve import examples as I

RUN = 0.001  # USD


def half_width(tasks: float, trials: int, between: float, within: float) -> float:
    return 196 * math.sqrt((between + within / trials) / tasks)


if __name__ == "__main__":
    between, within = I.parts_of_variance(I.batches())
    best = {}
    for per_task, budget in ((2.0, 200.0), (0.0, 3.2)):
        rows = {k: half_width(budget // (per_task + k * RUN), k, between, within)
                for k in (1, 2, 4, 8, 16, 32, 64, 128)}  # fmt: skip
        best[per_task] = min(rows, key=rows.get)
        print(f"a batch for {per_task:.0f} USD, {budget:g} USD in all: "
              + ", ".join(f"{k} trials +-{w:.1f}" for k, w in rows.items()))  # fmt: skip
        formula = math.sqrt(per_task / RUN * within / between)
        print(f"  best of these: {best[per_task]} trials; formula: {max(1.0, formula):.0f}")
    assert best[2.0] in (32, 64) and best[0.0] == 1
