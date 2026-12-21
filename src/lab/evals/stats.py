"""Eval statistics: intervals that respect tasks, paired comparisons, and how many tasks it takes.

``lab.core.stats.wilson`` treats every run as an independent coin flip. In an agent eval the runs
are not independent: each task is run several times, and an agent that fails a hard task tends to
fail it again. The runs come in clusters, one per task, and the interval must be drawn over tasks.

* ``cluster_bootstrap`` resamples whole tasks with all their trials and returns the percentile
  interval of the success rate.
* ``design_effect`` says by how much clustering inflates the variance: with ``m`` trials per task
  and an intra-class correlation ``icc`` it is ``1 + (m - 1) icc``, and the effective number of
  independent runs is ``n / design_effect``.
* ``paired_bootstrap`` compares two agents on the same tasks. The difference per task removes
  the difficulty of the task, which both agents share, so a paired comparison needs far fewer
  tasks than two separate intervals.
* ``tasks_needed`` and ``zero_failure_runs`` answer the planning questions: how many tasks to see
  a given difference, and how many runs without a failure show a given success rate.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence


def _rate(trials: Sequence[Sequence[bool]]) -> float:
    raise NotImplementedError


def cluster_bootstrap(
    trials: Mapping[str, Sequence[bool]],
    *,
    reps: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float]:
    """Percentile interval of the success rate, resampling tasks with all their trials."""
    raise NotImplementedError


def icc(trials: Mapping[str, Sequence[bool]]) -> float:
    """Intra-class correlation of the outcomes within a task (one-way ANOVA estimator).

    0 means the trials of a task are as different as runs of different tasks; 1 means every task
    is either always solved or never. Assumes the same number of trials per task.
    """
    raise NotImplementedError


def design_effect(trials_per_task: int, correlation: float) -> float:
    raise NotImplementedError


def effective_runs(trials: Mapping[str, Sequence[bool]]) -> float:
    """How many independent runs the clustered runs are worth."""
    raise NotImplementedError


def paired_bootstrap(
    a: Mapping[str, Sequence[bool]],
    b: Mapping[str, Sequence[bool]],
    *,
    reps: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Mean difference of the success rates of ``a`` and ``b`` on their common tasks, with the
    percentile interval from resampling tasks: (difference, low, high)."""
    raise NotImplementedError


def tasks_needed(
    sd_diff: float, delta: float, *, z_alpha: float = 1.96, z_beta: float = 0.84
) -> int:
    """Tasks for a paired comparison to detect a difference ``delta`` with 80 percent power at the
    5 percent level, if the per-task differences have standard deviation ``sd_diff``."""
    raise NotImplementedError


def unpaired_tasks_needed(
    p: float, delta: float, *, z_alpha: float = 1.96, z_beta: float = 0.84
) -> int:
    """Tasks per agent for two independent shares around ``p`` to differ by ``delta``."""
    raise NotImplementedError


def zero_failure_runs(max_failure_rate: float, confidence: float = 0.95) -> int:
    """Runs without a single failure needed to show that the failure rate is below the bound.

    From ``(1 - q)^n <= 1 - confidence``; for 95 percent this is close to the rule of three,
    ``3 / q``.
    """
    raise NotImplementedError


def upper_bound_zero(n: int, confidence: float = 0.95) -> float:
    """The upper end of the one-sided interval of a rate after ``n`` runs with zero events."""
    raise NotImplementedError
