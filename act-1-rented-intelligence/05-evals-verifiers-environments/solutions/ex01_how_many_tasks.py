"""Exercise 05.1: how many tasks a comparison and a reliability claim need.

From the recorded runs of chapter 04: the per-task differences between the designed agent and
the static prompt (three providers, first two trials each), the number of tasks a paired
comparison needs to detect 5 points with 80 percent power, and the number two independent samples
would need. Then the runs without a failure that show 99.9 percent per ticket, and the tasks that
are with four trials per task at an intra-class correlation of 0.5.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex01_how_many_tasks.py
"""

from __future__ import annotations

import statistics

from lab.agent import examples as a4
from lab.evals.stats import (
    design_effect,
    paired_bootstrap,
    tasks_needed,
    unpaired_tasks_needed,
    zero_failure_runs,
)


def pooled(design: str) -> dict[str, list[bool]]:
    out = {}
    for p in a4.PROVIDERS:
        out |= {f"{p}:{t}": o[:2] for t, o in a4.trials(a4.runs(p, design)).items()}
    return out


def main() -> None:
    skills, static = pooled("skills"), pooled("static")
    diffs = [sum(skills[t]) / 2 - sum(static[t]) / 2 for t in skills]
    sd = statistics.stdev(diffs)
    diff, lo, hi = paired_bootstrap(skills, static)
    p = sum(map(sum, static.values())) / (2 * len(static))
    paired, unpaired = tasks_needed(sd, 0.05), unpaired_tasks_needed(p, 0.05)
    print(f"skills - static: {diff:+.1%} ({lo:+.1%} to {hi:+.1%}), sd of the differences {sd:.3f}")
    print(f"tasks to detect 5 points: paired {paired}, two independent samples {unpaired} each")

    runs = zero_failure_runs(0.001)
    per_task = 4 / design_effect(4, 0.5)
    tasks = round(runs / per_task)
    print(f"runs without a failure for 99.9 percent: {runs}")
    print(
        f"with 4 trials per task and icc 0.5 each task is worth {per_task:.1f} runs: {tasks} tasks"
    )

    assert lo > 0 and paired < unpaired
    assert 2900 <= runs <= 3000 and 1800 <= tasks <= 1900


if __name__ == "__main__":
    main()
