"""Interview exercise 06 (without AI): sizing a handover on paper.

1. How many runs without a single failure show a success rate of 99.9 percent with 95 percent
   confidence? Give the exact formula and the rule of thumb.
2. An agent's true failure rate is 0.05 percent. What is the chance that it passes that plan?
3. A suite has 500 tasks with 6 trials each, and the intra-class correlation within a task is
   0.3. How many independent runs is a clean pass worth, and what failure rate does it bound?
4. A test stops at its first failure. An agent fails 1 percent of tickets; one run costs 0.2
   cents. What does a No-Go cost on average, and what does a Go cost?
5. In a pilot of 500 tickets the team errs on 1 percent, the agent on 2 percent, independently.
   About how many disagreements do you expect?
6. The customer has 2,200 tickets a month, a person needs a tenth of an hour per ticket at 45
   USD per hour. What does a Go in a workflow with a quarter of the tickets save per month?

Reference solution for comparing afterwards:

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/interview_handover_sizing.py
"""

from __future__ import annotations

import math

from lab.handover.requirement import expected_runs, go_probability, runs_needed, upper_bound


def main() -> None:
    n = runs_needed(0.999)
    print(f"1. n >= ln(0.05) / ln(0.999) = {n}; rule of three: 3 / 0.001 = 3,000")
    assert n == 2995

    p = go_probability(0.0005, n)
    print(f"2. (1 - 0.0005)^{n} = {p:.3f}, about exp(-1.5) = {math.exp(-1.5):.3f}")
    assert abs(p - 0.223) < 0.002

    eff = 500 * 6 / (1 + 5 * 0.3)
    print(
        f"3. 3,000 runs worth {eff:,.0f}; bound {upper_bound(0, round(eff)):.2%} (about 3 / 1,200)"
    )
    assert eff == 1200

    runs = expected_runs(0.01, 3000)
    print(
        f"4. No-Go after about {runs:.0f} runs, {runs * 0.002:.2f} USD; a Go {3000 * 0.002:.2f} USD"
    )
    assert round(runs) == 100

    d = 500 * (0.01 * 0.98 + 0.02 * 0.99)
    print(f"5. 500 x (0.01 x 0.98 + 0.02 x 0.99) = {d:.1f} disagreements")
    assert round(d) == 15

    saved = 2200 * 0.25 * 0.1 * 45
    print(f"6. 550 tickets x 0.1 hours = 55 hours, {saved:,.0f} USD per month")
    assert saved == 2475


if __name__ == "__main__":
    main()
