"""Interview exercise 05 (without AI): eval statistics on paper.

1. An environment has 64 tasks with 2 trials each; pass@1 is 50 percent and the intra-class
   correlation of the outcomes within a task is 0.6. What is the design effect, how many
   independent runs are the 128 runs worth, and how much wider is the honest 95 percent
   interval than the one that treats all runs as independent (normal approximation)?
2. A judge has a true positive rate of 0.9 and a true negative rate of 0.75. On new episodes it
   passes 70 percent. What is the true success rate?
3. An injection suite of 150 attacked runs had no success. What is the 95 percent upper bound
   of the attack success rate, and how many runs without a success show it is below 0.1 percent?
4. An agent handles 92 percent of tickets right, independently. How many tickets per request
   bring the solve rate of a request below 50 percent, and what is the solve rate of a request
   of 6 tickets?
5. Two agents are compared on the same tasks; the per-task differences of their success rates
   have a standard deviation of 0.35. How many tasks detect a difference of 5 points with
   80 percent power at the 5 percent level?

Reference solution for comparing afterwards:

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/interview_eval_statistics.py
"""

from __future__ import annotations

import math

from lab.evals.judge import corrected_rate
from lab.evals.stats import design_effect, tasks_needed, upper_bound_zero, zero_failure_runs


def main() -> None:
    deff = design_effect(2, 0.6)
    n_eff = 128 / deff
    widen = math.sqrt(deff)
    print(
        f"1. design effect {deff:.1f}, worth {n_eff:.0f} runs, interval {widen:.2f} times as wide"
    )
    print(
        f"   half width: {1.96 * math.sqrt(0.25 / 128):.3f} naive, {1.96 * math.sqrt(0.25 / n_eff):.3f} honest"
    )
    assert math.isclose(deff, 1.6) and round(n_eff) == 80

    p = corrected_rate(0.70, 0.9, 0.75)
    print(f"2. true success rate (0.70 + 0.75 - 1) / (0.9 + 0.75 - 1) = {p:.3f}")
    assert math.isclose(p, 0.45 / 0.65)

    bound, runs = upper_bound_zero(150), zero_failure_runs(0.001)
    print(
        f"3. upper bound {bound:.2%} (rule of three: {3 / 150:.0%}); below 0.1 percent: {runs} runs"
    )
    assert 0.019 < bound < 0.021 and 2990 <= runs <= 3000

    m = math.ceil(math.log(0.5) / math.log(0.92))
    print(
        f"4. 0.92^{m} = {0.92**m:.3f} < 0.5 (0.92^{m - 1} = {0.92 ** (m - 1):.3f}); 6 tickets: {0.92**6:.3f}"
    )
    assert m == 9 and 0.60 < 0.92**6 < 0.61

    n = tasks_needed(0.35, 0.05)
    print(f"5. ((1.96 + 0.84) x 0.35 / 0.05)^2 = {n} tasks")
    assert n == 385


if __name__ == "__main__":
    main()
