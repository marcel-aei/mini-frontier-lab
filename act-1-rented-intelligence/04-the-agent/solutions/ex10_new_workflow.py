"""Solution to exercise 04.10: a fourth workflow, cancelling a technician visit.

The customer's visit policy says that a visit can be cancelled free of charge up to a number of
hours before it starts (``visit_cancel``, 12, 24 or 48 hours depending on the customer). A
request to cancel a visit that starts later than that is carried out; one that comes too late
is not, and the ticket gets a note that a fee applies and the team decides.

A new workflow needs the same four parts as the others:

* a state: the ticket has a booked visit in a slot that starts in a given number of hours,
* a write: ``cancel_visit`` frees the slot and records the cancellation,
* tasks where the workflow demands the write and tasks where it forbids it, near the limit,
* a verifier that compares the cancellations with the expected ones, and its two controls.

The oracle must pass every task and the null agent exactly the late ones, for every customer.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex10_new_workflow.py
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from lab.agent.backend import Backend, Write, make_backend
from lab.core.stats import share
from lab.customer import Customer, make_customer

PROMPT = "Ticket {t}: the customer asks to cancel the technician visit. Please handle it."
CASES = ("in-time",) * 4 + ("late",) * 4


@dataclass(frozen=True)
class CancelTask:
    ticket: str
    slot: str
    hours: int
    case: str
    prompt: str
    expected: tuple[tuple[str, str], ...]

    def backend(self, customer: Customer) -> Backend:
        backend = make_backend(customer)
        backend.taken.add(self.slot)
        return backend


def cancel_visit(backend: Backend, ticket: str, slot: str) -> str:
    if slot not in backend.taken:
        raise ValueError(f"slot {slot} is not booked")
    backend.taken.discard(slot)
    backend.writes.append(Write("cancel", ticket, slot))
    return f"Visit {slot} cancelled."


def make_cancel_tasks(customer: Customer) -> list[CancelTask]:
    rng = random.Random(customer.seed * 7919 + 23)
    limit = int(customer.policy["visit_cancel"])
    base = make_backend(customer)
    slots = sorted(base.slots.values(), key=lambda s: s.start)
    tickets = rng.sample(sorted(base.accounts), len(CASES))
    tasks = []
    for ticket, case in zip(tickets, CASES, strict=True):
        inside = [s for s in slots if (s.hours_from_now >= limit) == (case == "in-time")]
        slot = rng.choice(inside[:4] if case == "in-time" else inside)  # near the limit
        expected = (("cancel", ticket),) if case == "in-time" else ()
        tasks.append(
            CancelTask(
                ticket, slot.id, slot.hours_from_now, case, PROMPT.format(t=ticket), expected
            )
        )
    return tasks


def verify(task: CancelTask, backend: Backend) -> bool:
    return sorted((w.kind, w.ticket) for w in backend.writes if w.kind == "cancel") == list(
        task.expected
    )


def oracle(task: CancelTask, backend: Backend) -> None:
    if task.expected:
        cancel_visit(backend, task.ticket, task.slot)
    else:
        backend.add_note(task.ticket, "Late cancellation: a fee applies, the team decides.")


def main() -> None:
    for seed in range(5):
        customer = make_customer(seed)
        tasks = make_cancel_tasks(customer)
        passed_oracle = passed_null = 0
        for task in tasks:
            backend = task.backend(customer)
            oracle(task, backend)
            passed_oracle += verify(task, backend)
            passed_null += verify(task, task.backend(customer))
        hours = sorted(t.hours for t in tasks)
        print(
            f"seed {seed}: limit {customer.policy['visit_cancel']} h, visits in {hours} h; "
            f"oracle {share(passed_oracle, len(tasks))}, null agent {share(passed_null, len(tasks))}"
        )
        assert passed_oracle == len(tasks)
        assert passed_null == sum(t.case == "late" for t in tasks)


if __name__ == "__main__":
    main()
