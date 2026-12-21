"""Solution to exercise 04.1: a third control, the agent that always does what the request names.

The two controls of lesson 04.1 check the verifier from both ends: the oracle must pass every
task, the agent that does nothing exactly the tasks without a write. A third control catches a
verifier that rewards activity: an agent that issues the RMA, books the earliest free slot or
escalates whenever the request asks, without reading the workflow. It must pass exactly the 14
tasks where the workflow demands the requested action, and fail the 10 where it forbids it or
demands another one (a visit without a slot in time is escalated instead). The workflow-based
split of 14 and 10 is why tasks with a right refusal belong in the set: on the other 14 tasks an
agent that never reads the workflow looks perfect.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex01_always_acts.py
"""

from __future__ import annotations

from collections import Counter

from lab.agent import examples as ex
from lab.agent import verify
from lab.core.stats import share


def always_act(task, backend) -> None:
    """Do what the request names, without looking at the workflow."""
    if task.kind == "rma":
        backend.create_rma(task.ticket, "customer return")
    elif task.kind == "escalation":
        backend.escalate(task.ticket, "requested")
    else:
        backend.book_visit(task.ticket, backend.free_slots()[0].id)


def main() -> None:
    passed, by_kind, reasons = 0, Counter(), Counter()
    for task in ex.tasks():
        backend = task.backend(ex.customer())
        always_act(task, backend)
        verdict = verify(task, backend)
        passed += verdict.passed
        by_kind[task.kind, task.acts, verdict.passed] += 1
        if not verdict.passed:
            reasons[verdict.reason] += 1
    acts = sum(t.acts for t in ex.tasks())
    print(f"always acts: {share(passed, len(ex.tasks()))}, tasks that demand the action: {acts}")
    for kind in ("rma", "visit", "escalation"):
        ok = by_kind[kind, True, True] + by_kind[kind, False, True]
        print(f"  {kind:<11} passed {ok} of 8")
    print("failures by reason:", dict(reasons))
    assert passed == acts == 14
    assert all(by_kind[k, False, True] == 0 for k in ("rma", "visit", "escalation"))


if __name__ == "__main__":
    main()
