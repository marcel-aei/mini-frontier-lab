"""Exercise 06.2: fresh tasks or repeated trials, for the same number of runs.

The customer can pay for 3,000 runs. They can go to 3,000 fresh tasks run once, or to fewer
tasks run several times. Per design, the bound a clean suite shows on the failure rate per
ticket, at the intra-class correlation of each provider's runs in chapter 05:

    n_eff = n_tasks k / (1 + (k - 1) rho)

A calculation; the correlations are measured.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex02_fresh_or_repeated.py
"""

from __future__ import annotations

from lab.evals import examples as ex05
from lab.evals.stats import icc
from lab.handover.requirement import suite_bounds

RUNS = 3000


def main() -> None:
    rho = {p: icc(ex05.trials(ex05.env_runs(p))) for p in ex05.PROVIDERS}
    print("trials k  tasks  " + "  ".join(f"{p} (icc {r:.2f})" for p, r in rho.items()))
    best = {}
    for k in (1, 2, 3, 5, 10):
        tasks = RUNS // k
        bounds = {p: suite_bounds(tasks, k, r).design for p, r in rho.items()}
        print(f"{k:>8} {tasks:>6}  " + "  ".join(f"{b:>18.3%}" for b in bounds.values()))
        for p, b in bounds.items():
            best.setdefault(p, (b, k))
            if b < best[p][0]:
                best[p] = (b, k)
    # two trials are worth 2 / (1 + rho) runs, so the second adds (1 - rho) / (1 + rho)
    second = {p: (1 - r) / (1 + r) for p, r in rho.items()}
    for p, w in second.items():
        print(f"{p:<10} a second trial is worth {w:.0%} of a fresh task")
    assert second["anthropic"] < 0.1
    assert all(k == 1 for _, k in best.values())
    assert suite_bounds(RUNS, 1, rho["anthropic"]).design <= 0.001


if __name__ == "__main__":
    main()
