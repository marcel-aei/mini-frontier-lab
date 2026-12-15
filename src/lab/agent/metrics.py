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
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")
    return 1.0 - comb(n - c, k) / comb(n, k)


def pass_hat_k(n: int, c: int, k: int) -> float:
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")
    return comb(c, k) / comb(n, k)


def by_task(results: Iterable[tuple[str, bool]]) -> dict[str, list[bool]]:
    """Group (task id, passed) pairs by task, keeping the order of the trials."""
    out: dict[str, list[bool]] = {}
    for task, passed in results:
        out.setdefault(task, []).append(passed)
    return out


def mean_over_tasks(trials: dict[str, Sequence[bool]], k: int, metric=pass_hat_k) -> float:
    values = [metric(len(t), sum(t), k) for t in trials.values()]
    return sum(values) / len(values)


def curve(trials: dict[str, Sequence[bool]], metric=pass_hat_k) -> list[float]:
    """The metric for k = 1 .. n (the smallest number of trials of any task)."""
    n = min(len(t) for t in trials.values())
    return [
        mean_over_tasks({key: t[:n] for key, t in trials.items()}, k, metric)
        for k in range(1, n + 1)
    ]


def always(trials: dict[str, Sequence[bool]]) -> tuple[int, int]:
    """(tasks solved in every trial, tasks): pass^n as a share for ``lab.core.stats``."""
    return sum(all(t) for t in trials.values()), len(trials)


def runs(trials: dict[str, Sequence[bool]]) -> tuple[int, int]:
    """(successful trials, trials): pass@1 as a share."""
    return sum(sum(t) for t in trials.values()), sum(len(t) for t in trials.values())


def per_success(items: Sequence) -> dict[str, float]:
    """What a design spends for each run it gets right: tokens read and written, dollars and
    steps of all its runs, divided by the successful runs (``inf`` without any). Token
    efficiency is a measure beside the success rate: two designs with the same pass rate can
    differ several-fold here."""
    solved = sum(r.passed for r in items)
    tokens = sum(r.usage.prompt_tokens + r.usage.output_tokens for r in items)
    cost = sum(r.cost_usd for r in items)
    steps = sum(r.steps for r in items)
    if not solved:
        return {"tokens": float("inf"), "usd": float("inf"), "steps": float("inf")}
    return {"tokens": tokens / solved, "usd": cost / solved, "steps": steps / solved}
