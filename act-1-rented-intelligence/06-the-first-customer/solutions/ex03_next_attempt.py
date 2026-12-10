"""Exercise 06.3: what the next attempt at the handover test costs, and what it would bring.

Assume a fix halves every workflow's measured failure rate. The next test then passes with
probability (1 - q/2)^n over the plan's n runs, and it costs its expected runs, which a test that
stops at its first failure keeps small for a bad workflow. The share of the customer's tickets the
agent would handle alone counts the workflows that would pass with 80 percent or more.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex03_next_attempt.py
"""

from __future__ import annotations

from lab.handover import examples as ex
from lab.handover.gate import Plan
from lab.handover.requirement import expected_runs, go_probability
from lab.handover.traffic import SHARE


def main() -> None:
    plan = Plan()
    for p in ex.PROVIDERS:
        cost, alone = 0.0, 0.0
        for r in (r for r in ex.gate_results() if r.provider == p):
            q = r.failures / r.runs / 2
            go = go_probability(q, plan.runs)
            runs = expected_runs(q, plan.runs)
            cost += runs * r.cost_per_run
            alone += SHARE[r.workflow] if go >= 0.8 else 0.0
            print(f"{p:<10}{r.workflow:<11} q/2 {q:.3%}  Go {go:6.1%}  expected runs {runs:7,.0f}")
            assert 0 < runs <= plan.runs and (q > 0 or go == 1.0)
        print(
            f"{p:<10}expected cost {cost:.2f} USD, alone with 80% or more: {alone:.0%} of the tickets\n"
        )


if __name__ == "__main__":
    main()
