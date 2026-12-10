"""Exercise 06.1: a test plan that passes a good agent and refuses one at the target.

The quality manager wants a plan that passes an agent with a true failure rate of 0.02 percent
at least 80 percent of the time and an agent at 0.1 percent at most 5 percent of the time. Every
plan sized with ``runs_needed`` meets the second condition by construction; the first decides how
many failures the plan must allow. The test then costs its runs times the cost of one run, here
Haiku's mean cost per single-ticket task in the recorded runs of chapter 05.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex01_test_plan.py
"""

from __future__ import annotations

from lab.evals import examples as ex05
from lab.handover.requirement import go_probability, runs_needed


def main() -> None:
    good, bad = 0.0002, 0.001
    for allowed in range(6):
        n = runs_needed(0.999, allowed)
        p_good, p_bad = go_probability(good, n, allowed), go_probability(bad, n, allowed)
        print(f"{allowed} allowed: {n:,} runs, Go for 0.02% {p_good:.1%}, for 0.1% {p_bad:.1%}")
        assert p_bad <= 0.05
        if p_good >= 0.8:
            break
    level1 = [r for r in ex05.env_runs("anthropic") if r.task.level == 1]
    per_run = sum(r.cost_usd for r in level1) / len(level1)
    print(f"\nsmallest plan: {allowed} failures allowed, {n:,} runs")
    print(f"cost for Haiku at {per_run:.5f} USD per run: {n * per_run:.2f} USD per workflow")
    assert (allowed, n) == (2, 6294)


if __name__ == "__main__":
    main()
