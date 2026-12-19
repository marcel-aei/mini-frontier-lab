"""Exercise 06.3: pass@1 and pass^2 of the small models, per level of the suite.

pass@1 is the share of runs that solve their task; pass^2 the share of tasks solved in both
trials. Where the two part, a customer who sends the same kind of request twice sees a worse
agent than the average says. From the recorded suite on the signed workflows.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex03_pass_hat_two_by_level.py
"""

from __future__ import annotations

from lab.agent.metrics import always
from lab.core.stats import share
from lab.handover import examples as ex


def main() -> None:
    gaps = {}
    for p in ex.PROVIDERS:
        runs = ex.suite_runs(ex.SMALL[p])
        print(ex.SMALL[p])
        for level in sorted({r.task.level for r in runs}):
            mine = [r for r in runs if r.task.level == level]
            k, n = sum(r.passed for r in mine), len(mine)
            both, tasks = always(ex.trials(mine))
            gaps[p, level] = k / n - both / tasks
            print(f"  level {level}: pass@1 {share(k, n):<22} pass^2 {share(both, tasks)}")
    worst = max(gaps, key=gaps.get)
    print(f"\nlargest gap: {worst[0]} on level {worst[1]}, {gaps[worst]:.0%}")
    assert all(g >= 0 for g in gaps.values())
    assert worst[0] == "gemini"


if __name__ == "__main__":
    main()
