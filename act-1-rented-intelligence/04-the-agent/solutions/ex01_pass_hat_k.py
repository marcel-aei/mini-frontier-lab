"""Solution to exercise 04.1: three ways to compute pass^k, and which assumption breaks.

The designed agent of lesson 04.1 never fails in the recorded runs, so every estimate is 1. The
solution uses the designs that do fail: the raw API, the static prompt and the subagent (two
trials per task) and the portal (four trials per return task). For each provider and design
with at least one failure, pass^k for k = 1 to the number of trials:

* ``unbiased``: C(c, k) / C(n, k) per task, averaged over tasks (``lab.agent.metrics``).
* ``pooled``: p^k with the success rate p of all trials pooled. It assumes that every task has
  the same success probability.
* ``per task``: (c / n)^k per task, averaged. It allows tasks to differ, but (c / n)^k is not an
  unbiased estimate of p^k for a task: with c = 3 of 4, (3/4)^4 = 0.32, while C(3, 4) / C(4, 4) = 0,
  because none of the four trials can be a run of four successes without the failure.

Pooling is wrong in a predictable direction: the mean of p_i^k over tasks is never smaller than
(mean p_i)^k (Jensen's inequality), and the gap grows the more the failures concentrate on a few
tasks. Against the unbiased estimate, pooling errs low when failures concentrate (one task fails
every trial) and is close when they are spread over many tasks (one failure each). In the
recorded runs, pooling errs low for the five pairs where a task failed in more than one trial,
most for the portal runs of Gemini (pooled p^4 = 0.32, unbiased 0.75), where two tasks fail in
every trial and no other ever.
Where every failing task failed once, pooling is exact to within 0.001.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex01_pass_hat_k.py
"""

from __future__ import annotations

from lab.agent import examples as ex
from lab.agent import metrics


def estimates(trials: dict[str, list[bool]], k: int) -> tuple[float, float, float]:
    n_runs = sum(len(t) for t in trials.values())
    p = sum(sum(t) for t in trials.values()) / n_runs
    unbiased = metrics.mean_over_tasks(trials, k)
    per_task = sum((sum(t) / len(t)) ** k for t in trials.values()) / len(trials)
    return unbiased, p**k, per_task


def designs(provider: str):
    for design in ("raw", "static", "subagent"):
        yield design, ex.runs(provider, design)
    yield "portal", ex.screen_runs(provider)


def main() -> None:
    lows = 0
    for provider in ex.PROVIDERS:
        for design, items in designs(provider):
            trials = ex.trials(items)
            failed = sum(not all(t) for t in trials.values())
            if not failed:
                continue
            n = min(len(t) for t in trials.values())
            print(f"{provider} {design}: {failed} of {len(trials)} tasks failed at least once")
            print("  k   unbiased   pooled p^k   mean of p_i^k")
            previous = 1.0
            for k in range(1, n + 1):
                unbiased, pooled, per_task = estimates(trials, k)
                print(f"  {k}   {unbiased:8.3f}   {pooled:10.3f}   {per_task:13.3f}")
                if k == 1:
                    assert abs(unbiased - pooled) < 1e-12 and abs(per_task - pooled) < 1e-12
                assert per_task >= pooled - 1e-12  # Jensen: averaging p_i^k never falls below p^k
                assert per_task >= unbiased - 1e-12  # (c/n)^k >= C(c,k)/C(n,k) for every task
                assert unbiased <= previous + 1e-12  # pass^k cannot grow with k
                previous = unbiased
            lows += pooled < unbiased
            print()
    print(f"Pooled p^k below the unbiased pass^k at the largest k: {lows} pairs.")
    print("Pooling assumes equal tasks; it errs low where failures concentrate on a few tasks.")
    print("(c/n)^k per task errs high, because it treats the observed rate as the true one.")


if __name__ == "__main__":
    main()
