"""pass@k and pass^k: how often an agent can solve a task, and how often it always does.

Run every task ``n`` times. A task with ``c`` successes contributes

* ``pass@k = 1 - C(n - c, k) / C(n, k)``: at least one of ``k`` trials succeeds. That is what a
  user who may retry sees, and what a benchmark of capability reports.
* ``pass^k = C(c, k) / C(n, k)``: all ``k`` trials succeed. That is what a customer who lets the
  agent act on every ticket needs: it must not fail on the third try.

Both are unbiased estimates for ``k <= n`` (Chen et al. 2021 for pass@k, Yao et al. 2024 for
pass^k), averaged over tasks. For ``k = n``, pass^n is the share of tasks solved in every trial:
a share of tasks, with the Wilson interval of ``lab.core.stats``.

Trials of the same task are not independent: an agent that fails a hard task tends to fail it
again. The Wilson interval of a pass@1 over all trials is therefore too narrow; chapter 05 builds
intervals that respect the clustering. Here every pass@1 is also given per task.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import comb


def pass_at_k(n: int, c: int, k: int) -> float:
    raise NotImplementedError


def pass_hat_k(n: int, c: int, k: int) -> float:
    raise NotImplementedError


def by_task(results: Iterable[tuple[str, bool]]) -> dict[str, list[bool]]:
    """Group (task id, passed) pairs by task, keeping the order of the trials."""
    raise NotImplementedError


def mean_over_tasks(trials: dict[str, Sequence[bool]], k: int, metric=pass_hat_k) -> float:
    raise NotImplementedError


def curve(trials: dict[str, Sequence[bool]], metric=pass_hat_k) -> list[float]:
    """The metric for k = 1 .. n (the smallest number of trials of any task)."""
    raise NotImplementedError


def always(trials: dict[str, Sequence[bool]]) -> tuple[int, int]:
    """(tasks solved in every trial, tasks): pass^n as a share for ``lab.core.stats``."""
    raise NotImplementedError


def runs(trials: dict[str, Sequence[bool]]) -> tuple[int, int]:
    """(successful trials, trials): pass@1 as a share."""
    raise NotImplementedError
