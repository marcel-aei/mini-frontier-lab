"""Exercise 06.11: what the gateway costs per suite task, and where its effect would show.

The gateway adds one sentence on placeholders to the system prompt and replaces values by tokens.
Per small model, from the recorded suite with and without the gateway: the cost per run on both,
its relative change, and the paired difference in pass@1 per level, with the interval over tasks.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex11_gateway_cost.py
"""

from __future__ import annotations

from lab.evals.stats import paired_bootstrap
from lab.gateway import examples as gx
from lab.handover import examples as ex


def main() -> None:
    change = {}
    for model in gx.SMALL.values():
        plain, masked = ex.suite_runs(model), gx.gateway_runs(model).runs
        c_plain = sum(r.cost_usd for r in plain) / len(plain)
        c_masked = sum(r.cost_usd for r in masked) / len(masked)
        change[model] = c_masked / c_plain - 1
        print(
            f"{model:<22}USD per run {c_plain:.5f} plain, {c_masked:.5f} gateway ({change[model]:+.1%})"
        )
        for level in (1, 2, 3, 4):
            a = ex.trials(r for r in masked if r.task.level == level)
            b = ex.trials(r for r in plain if r.task.level == level)
            d, lo, hi = paired_bootstrap(a, b)
            print(f"{'':<22}level {level}: gateway minus plain {d:+.1%} ({lo:+.1%} to {hi:+.1%})")
    assert all(0.01 < abs(c) < 0.05 for c in change.values()), change


if __name__ == "__main__":
    main()
