"""Solution to exercise 04.16: what the failures of the contract runs have in common.

The contract runs of lesson 04.16 move the calendar between triage and execution. Afterwards the
workflow demands a visit in another slot where one is left in time, and an escalation where none
is: always after ``window-full``, and after ``slot-gone`` when the slot taken was the last one in
time. Sorted by the expected write and the verifier's reason, 42 of the 46 failures of both
pipelines are the same one, a missing escalation: the visit workflow says escalate, the
escalation workflow says not yet, since the ticket is not yet due, and the agents hand off
nothing or the executor refuses the escalation. Checking the handoff's state cannot repair that,
which is why the checked pipeline is not more often right: the failure is a gap between two
workflows, a question for the customer.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex16_contract_failures.py
"""

from __future__ import annotations

from collections import Counter

from lab.agent import examples as ex


def main() -> None:
    total = Counter()
    for p in ex.PROVIDERS:
        failed = Counter()
        for r in ex.contract_runs(p):
            expected = r.task.expected[0][0]
            for name, verdict in (("as it was", r.unchecked), ("checked", r.checked)):
                if not verdict.passed:
                    failed[name, expected, verdict.reason] += 1
                    total[expected, verdict.reason] += 1
        print(f"{p:<10}" + "; ".join(f"{' '.join(k)}: {v}" for k, v in sorted(failed.items())))
    print("all failures:", {" ".join(k): v for k, v in total.items()})
    assert total["escalation", "missing"] >= 0.9 * sum(total.values())


if __name__ == "__main__":
    main()
