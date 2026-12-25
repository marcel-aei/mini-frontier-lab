"""Exercise 15.11: the alarm on the last five minutes at ten times the requests.

More requests do not calm it: five minutes then hold a hundred requests instead of ten, and two
misses are still enough. Asking for five misses silences it for the customer of today, but then it
hardly sees a slow loss any more, which is what the alarm with the long windows is for.
"""

from __future__ import annotations

import numpy as np

from lab.ops import budget

OBJECTIVE = 0.99


if __name__ == "__main__":
    rng, months, rings = np.random.default_rng(0), 10, {}
    for scale in (1, 10):
        rate = budget.expected_month(scale)
        for _ in range(months):
            total = rng.poisson(rate)
            missed = rng.binomial(total, 0.005)
            for need in (1, 5):
                so_far = rings.get((scale, need), 0)
                rings[scale, need] = (
                    so_far + budget.simple_rings(missed, total, OBJECTIVE, at_least=need) / months
                )
        print(f"x{scale}: {rings[scale, 1]:.1f} alarms in a healthy month, "
              f"{rings[scale, 5]:.1f} if it needs five misses")  # fmt: skip
    # a slow loss: two percent miss, twice what is allowed, for the whole month
    total = rng.poisson(budget.expected_month())
    missed = rng.binomial(total, 0.02)
    slow = budget.rings(missed, total, OBJECTIVE, budget.ALARMS[2], at_least=5)
    print(f"two percent missed all month: {budget.simple_rings(missed, total, OBJECTIVE, at_least=5)} alarms with five misses, "
          f"the slow alarm rings after {slow / 60:.0f} hours")  # fmt: skip
    assert rings[10, 1] > rings[1, 1] and rings[1, 5] < 0.5 and slow is not None
