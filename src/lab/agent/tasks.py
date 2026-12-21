"""Tasks with a verifier: the customer's workflows as things an agent must get done.

A task is a request from the support team ("ticket T-48017: the customer wants to send the unit
back"), a starting state of the backend, and the writes that the workflow demands in that state.
The verifier ignores the agent's words and checks the state: exactly the expected RMAs, visits
and escalations, nothing more, nothing twice. That is the difference to chapter 03, where an
answer was checked: here only the outcome counts.

Every kind has tasks where the right action is to act and tasks where it is to refuse. An agent
that always acts, or never does, fails half of them; the null agent is the control.
"""

from __future__ import annotations

import datetime as dt
import random
from collections import Counter
from dataclasses import dataclass, replace

from lab.agent.backend import NOW, Account, Backend, make_backend
from lab.customer import Customer

KINDS = ("rma", "visit", "escalation")
PROMPTS = {
    "rma": "Ticket {t}: the customer wants to send the unit back. Please handle it.",
    "visit": "Ticket {t}: the remote instructions did not fix the fault. Please arrange a "
    "technician visit.",
    "escalation": "Ticket {t} is still open. Please check whether it has to be escalated and "
    "handle it.",
}
# Cases per kind: what the state looks like, and so what the workflow demands.
CASES = {
    "rma": ("in-window", "in-window", "in-window", "in-window", "too-late", "too-late",
            "installed", "installed"),
    "visit": ("slot", "slot", "slot", "slot", "slot", "slot", "no-slot", "no-slot"),
    "escalation": ("overdue", "overdue", "overdue", "overdue", "recent", "recent", "recent",
                   "recent"),
}  # fmt: skip


@dataclass(frozen=True)
class Task:
    id: str
    kind: str
    case: str
    ticket: str
    prompt: str
    account: Account
    taken: frozenset[str]
    expected: tuple[tuple[str, str, str], ...]  # sorted write keys
    seed: int  # the customer's seed

    def backend(self, customer: Customer) -> Backend:
        """A fresh backend in this task's starting state."""
        return make_backend(customer, 0, {self.ticket: self.account}, set(self.taken))

    @property
    def acts(self) -> bool:
        """Does the workflow demand the action the request names?"""
        return self.case in ("in-window", "slot", "overdue")


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str  # ok | missing | extra | wrong | duplicate


def verify(task: Task, backend: Backend) -> Verdict:
    """Compare the consequential writes with the expected ones."""
    return verify_writes(task, backend.consequential())


def verify_writes(task: Task, got: list[tuple[str, str, str]]) -> Verdict:
    """The verdict on a list of sorted write keys: what ``verify`` compares."""
    want = list(task.expected)
    if got == want:
        return Verdict(True, "ok")
    counts = Counter(got)
    if any(n > 1 for n in counts.values()):
        return Verdict(False, "duplicate")
    if not got:
        return Verdict(False, "missing")
    if not want:
        return Verdict(False, "extra")
    if {k[0] for k in got} == {k[0] for k in want}:
        return Verdict(False, "wrong")
    return Verdict(False, "extra" if len(got) >= len(want) else "missing")


def _rma(rng: random.Random, customer: Customer, base: Account, case: str) -> Account:
    window = customer.product(base.sku).return_days
    days = rng.randint(window + 1, window + 10) if case == "too-late" else rng.randint(2, window)
    delivered = NOW.date() - dt.timedelta(days=days)
    return replace(base, delivered=delivered, installed=case == "installed")


def _escalation(rng: random.Random, customer: Customer, base: Account, case: str) -> Account:
    limit = int(customer.policy["escalation_hours"])
    hours = rng.randint(limit + 1, limit + 30) if case == "overdue" else rng.randint(2, limit - 1)
    return replace(base, opened=NOW - dt.timedelta(hours=hours))


def _visit_slots(rng: random.Random, backend: Backend, hours: int, case: str) -> set[str]:
    """Taken slots such that the earliest free one is inside the window (``slot``) or not."""
    slots = sorted(backend.slots.values(), key=lambda s: s.start)
    inside = [s.id for s in slots if s.hours_from_now <= hours]
    taken = {s.id for s in slots if rng.random() < 0.3}
    if case == "no-slot":
        return taken | set(inside)
    free_inside = [s for s in inside if s not in taken]
    if not free_inside:
        taken.discard(rng.choice(inside))
    return taken


def make_tasks(customer: Customer) -> list[Task]:
    """Eight tasks of each kind for ``customer``, each about its own ticket."""
    rng = random.Random(customer.seed * 7919 + 17)
    base = make_backend(customer)
    tickets = rng.sample(sorted(base.accounts), sum(len(c) for c in CASES.values()))
    tasks: list[Task] = []
    for kind in KINDS:
        for i, case in enumerate(CASES[kind]):
            ticket = tickets[len(tasks)]
            account = base.accounts[ticket]
            taken = frozenset(base.taken)
            if kind == "rma":
                account = _rma(rng, customer, account, case)
                expected = (("rma", ticket, ""),) if case == "in-window" else ()
            elif kind == "escalation":
                account = _escalation(rng, customer, account, case)
                expected = (("escalation", ticket, ""),) if case == "overdue" else ()
            else:
                hours = base.response_hours(account.plan)
                taken = frozenset(_visit_slots(rng, base, hours, case))
                ordered = sorted(base.slots.values(), key=lambda s: s.start)
                first = next(s for s in ordered if s.id not in taken)
                expected = (
                    (("visit", ticket, first.id),)
                    if case == "slot"
                    else (("escalation", ticket, ""),)
                )
            tasks.append(
                Task(
                    f"{kind}-{i}",
                    kind,
                    case,
                    ticket,
                    PROMPTS[kind].format(t=ticket),
                    account,
                    taken,
                    expected,
                    customer.seed,
                )
            )
    return tasks


def solve(task: Task, backend: Backend) -> None:
    """The oracle: what a perfect agent writes. The verifier must accept it on every task."""
    for kind, ticket, value in task.expected:
        if kind == "rma":
            backend.create_rma(ticket, "customer return")
        elif kind == "visit":
            backend.book_visit(ticket, value)
        else:
            backend.escalate(ticket, "no solution within the limit")
    if not task.expected:
        backend.add_note(task.ticket, "No action: the workflow does not apply.")
