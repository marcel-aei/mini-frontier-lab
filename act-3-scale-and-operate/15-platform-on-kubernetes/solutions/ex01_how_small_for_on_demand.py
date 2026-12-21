"""Exercise 15.1: how small must a customer be for a GPU on demand to be off half of the day?

The day's arrivals are thinned: every task stays with the same probability, so the shape of the day
is kept. The card is paid less only when pauses are longer than the empty node is kept, and a
customer with such pauses finds the engine gone again and again.
"""

from __future__ import annotations

import numpy as np

from lab.ops import costs
from lab.serve import traffic

HALF = 5 * 3600  # of ten working hours
DAYS = 40


def average(per_day: float, tasks: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Paid seconds per day and the share of tasks that find no ready engine."""
    paid = late = kept = 0.0
    for _ in range(DAYS):
        some = tasks[rng.random(len(tasks)) < per_day / len(tasks)]
        d = costs.on_demand(some)
        paid, late, kept = paid + d.paid_seconds, late + d.late, kept + len(some)
    return paid / DAYS, late / kept


if __name__ == "__main__":
    day = traffic.day()
    tasks = np.array([r.arrival for r in day if r.cls != "batch" and r.after is None])
    rng, found = np.random.default_rng(0), {}
    for n in (len(tasks), 400, 200, 100, 50, 30, 20, 15, 10):
        found[n] = average(n, tasks, rng)
        print(f"{n:4d} tasks a day: {found[n][0] / 3600:5.2f} h paid, "
              f"{100 * found[n][1]:3.0f}% find no engine")  # fmt: skip
    small = max(n for n, (paid, _) in found.items() if paid <= HALF)
    print(f"at most half of the day: about {small} tasks, {len(tasks) / small:.0f} times fewer")
    assert found[len(tasks)][0] > 10 * 3600  # this customer pays for the whole day
    assert found[small][1] > 0.4  # and a customer small enough waits for almost every second answer
