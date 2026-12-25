"""Exercise 14.8: how many tasks it takes to detect a loss of one percentage point.

A paired comparison averages one difference per task, so its precision depends on how much those
differences scatter. Between two runs of bf16 they scatter by 4 points, and about 110 tasks would
do. Between bf16 and FP8 it is 6 points and about 330 tasks, between bf16 and INT4 16 points and
about 2,000. The harder a format changes the model, the more tasks it takes to pin its average
down, and more trials of the same 64 tasks do not help: with 32 trials, the scatter that is left
comes from the tasks.
"""

from __future__ import annotations

import numpy as np

from lab.evals.stats import tasks_needed
from lab.infer import examples as X


def scatter(fmt: str, run: str = "") -> float:
    """Standard deviation over the tasks of the difference to bf16 in the pass rate."""
    base, other = X.trials("bf16"), X.trials(fmt, run)
    return float(np.std([np.mean(other[t]) - np.mean(base[t]) for t in base], ddof=1))


if __name__ == "__main__":
    needed = {}
    for name, fmt, run in (("bf16 again", "bf16", X.FIRST_EVAL), ("fp8", "fp8", ""),
                           ("int4-gptq", "int4-gptq", "")):  # fmt: skip
        sd = scatter(fmt, run)
        needed[name] = tasks_needed(sd, 0.01)
        print(f"{name:10s} differences scatter by {sd * 100:.1f} points: "
              f"{needed[name]:,} tasks for one point, {tasks_needed(sd, 0.03):,} for three")  # fmt: skip
    assert needed["bf16 again"] < needed["fp8"] < needed["int4-gptq"]
