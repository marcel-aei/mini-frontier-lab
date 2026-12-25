"""Exercise 14.8: how many tasks it takes to detect a loss of one percentage point.

A paired comparison averages one difference per task, so its precision depends on how much those
differences scatter. Between bf16 and INT4 they scatter by 16 points, and it takes about 2,000
tasks; between bf16 and FP8 by 6.5 points, and about 330.

The scatter has two parts. One is chance: each pass rate is measured with 32 trials only, which
alone gives 7 points. The other is real: the format helps some tasks and hurts others. More
trials shrink the first part and not the second. For FP8 the scatter is all chance, so four times
the trials halve it, and about 100 tasks would do. For INT4 it is mostly real: four times the
trials still leave about 1,700 tasks. (A calculation; it takes the measured scatter as given.)
"""

from __future__ import annotations

import numpy as np

from lab.evals.stats import tasks_needed
from lab.infer import examples as X


def scatter(fmt: str) -> tuple[float, float]:
    """Over the tasks, the standard deviation of the difference to bf16 in the pass rate, and what
    of it chance alone would give between two independent runs."""
    base, other = X.trials("bf16"), X.trials(fmt)
    moved = [np.mean(other[t]) - np.mean(base[t]) for t in base]
    noise = [
        np.var(o[t], ddof=1) / len(o[t]) for t in base for o in (base, other)
    ]  # the variance of each measured pass rate
    return float(np.std(moved, ddof=1)), float(np.sqrt(sum(noise) / len(base)))


def with_more_trials(sd: float, chance: float, factor: int) -> float:
    """The scatter with ``factor`` times the trials: only the part from chance shrinks."""
    return float(np.sqrt(max(sd**2 - chance**2, 0.0) + chance**2 / factor))


if __name__ == "__main__":
    now, later = {}, {}
    for fmt in ("fp8", "int8", "int4-gptq"):
        sd, chance = scatter(fmt)
        now[fmt] = tasks_needed(sd, 0.01)
        later[fmt] = tasks_needed(with_more_trials(sd, chance, 4), 0.01)
        print(f"{fmt:10s} differences scatter by {sd * 100:.1f} points, {chance * 100:.1f} by chance: "
              f"{now[fmt]:,} tasks for one point, {later[fmt]:,} with four times the trials")  # fmt: skip
    assert now["fp8"] < now["int4-gptq"]
    assert later["fp8"] < now["fp8"] / 2 and later["int4-gptq"] > now["int4-gptq"] / 2
