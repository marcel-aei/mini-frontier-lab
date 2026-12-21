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
        raise NotImplementedError

    @property
    def acts(self) -> bool:
        """Does the workflow demand the action the request names?"""
        raise NotImplementedError


@dataclass(frozen=True)
class Verdict:
    passed: bool
    reason: str  # ok | missing | extra | wrong | duplicate


def verify(task: Task, backend: Backend) -> Verdict:
    """Compare the consequential writes with the expected ones."""
    raise NotImplementedError


def _rma(rng: random.Random, customer: Customer, base: Account, case: str) -> Account:
    raise NotImplementedError


def _escalation(rng: random.Random, customer: Customer, base: Account, case: str) -> Account:
    raise NotImplementedError


def _visit_slots(rng: random.Random, backend: Backend, hours: int, case: str) -> set[str]:
    """Taken slots such that the earliest free one is inside the window (``slot``) or not."""
    raise NotImplementedError


def make_tasks(customer: Customer) -> list[Task]:
    """Eight tasks of each kind for ``customer``, each about its own ticket."""
    raise NotImplementedError


def solve(task: Task, backend: Backend) -> None:
    """The oracle: what a perfect agent writes. The verifier must accept it on every task."""
    raise NotImplementedError
