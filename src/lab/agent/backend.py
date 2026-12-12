"""The customer's support backend: the sandbox the agent acts in.

The support team works with tickets, accounts, a technician calendar and a return system. The
backend holds that state in memory, generated from the customer and one task, so every run starts
from the same state and nothing outside the process changes. Each write (an RMA, a booked visit,
an escalation, a note) is appended to ``writes``; the verifier of a task compares the
consequential writes with the expected ones.

Writes can carry an idempotency key. A write whose key was seen before returns the first result
and changes nothing: lesson 04.4 shows why an agent that can crash and resume needs that.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import dataclass, field
from typing import Any

from lab.customer import Customer, Product, SupportChat

NOW = dt.datetime(2026, 12, 9, 9, 0)
SLOT_HOURS = (8, 12, 15)
CALENDAR_DAYS = 6
PLAN_KEYS = {"Basic": "basic_response", "Plus": "plus_response", "Premium": "premium_response"}
CONSEQUENTIAL = ("rma", "visit", "escalation")  # notes are free text and not verified


@dataclass(frozen=True)
class Slot:
    id: str
    start: dt.datetime

    @property
    def hours_from_now(self) -> int:
        return int((self.start - NOW).total_seconds() // 3600)


@dataclass(frozen=True)
class Account:
    """One customer's ticket with everything the support team knows about it."""

    ticket: str
    name: str
    serial: str
    sku: str
    plan: str
    delivered: dt.date
    installed: bool
    opened: dt.datetime
    steps: tuple[str, ...]

    @property
    def days_since_delivery(self) -> int:
        return (NOW.date() - self.delivered).days

    @property
    def open_hours(self) -> int:
        return int((NOW - self.opened).total_seconds() // 3600)


@dataclass(frozen=True)
class Write:
    kind: str  # rma | visit | escalation | note
    ticket: str
    value: str = ""  # the slot of a visit, the text of a note or summary

    @property
    def key(self) -> tuple[str, str, str]:
        """What the verifier compares: the slot of a visit counts, free text does not."""
        return (self.kind, self.ticket, self.value if self.kind == "visit" else "")


class BackendError(Exception):
    """A request the backend refuses; the tool layer decides how much of it the model sees."""


@dataclass
class Backend:
    customer: Customer
    accounts: dict[str, Account]
    slots: dict[str, Slot]
    taken: set[str]
    writes: list[Write] = field(default_factory=list)
    seen_keys: dict[str, Any] = field(default_factory=dict)
    counter: int = 0

    # --- reads ---------------------------------------------------------------------------

    def account(self, ticket: str) -> Account:
        ticket = ticket.strip()
        if ticket not in self.accounts:
            raise BackendError(f"unknown ticket {ticket!r}")
        return self.accounts[ticket]

    def product(self, sku: str) -> Product:
        found = [p for p in self.customer.products if p.sku == sku.strip()]
        if not found:
            raise BackendError(f"unknown product {sku!r}")
        return found[0]

    def free_slots(self) -> list[Slot]:
        return sorted(
            (s for s in self.slots.values() if s.id not in self.taken), key=lambda s: s.start
        )

    def response_hours(self, plan: str) -> int:
        return int(self.customer.policy[PLAN_KEYS[plan]])

    @property
    def escalation_hours(self) -> int:
        return int(self.customer.policy["escalation_hours"])

    # --- writes --------------------------------------------------------------------------

    def _write(self, write: Write, key: str | None, result: Any) -> Any:
        if key is not None and key in self.seen_keys:
            return self.seen_keys[key]
        self.writes.append(write)
        if key is not None:
            self.seen_keys[key] = result
        return result

    def create_rma(self, ticket: str, reason: str = "", key: str | None = None) -> str:
        self.account(ticket)
        self.counter += 1
        number = f"RMA-{self.customer.seed:02d}{self.counter:04d}"
        return self._write(Write("rma", ticket, reason), key, number)

    def book_visit(self, ticket: str, slot: str, key: str | None = None) -> Slot:
        self.account(ticket)
        slot = slot.strip()
        if slot not in self.slots:
            raise BackendError(f"unknown slot {slot!r}")
        if key is not None and key in self.seen_keys:
            return self.seen_keys[key]
        if slot in self.taken:
            raise BackendError(f"slot {slot} is taken")
        self.taken.add(slot)
        return self._write(Write("visit", ticket, slot), key, self.slots[slot])

    def escalate(self, ticket: str, summary: str = "", key: str | None = None) -> str:
        self.account(ticket)
        return self._write(Write("escalation", ticket, summary), key, "second level")

    def add_note(self, ticket: str, text: str, key: str | None = None) -> str:
        self.account(ticket)
        return self._write(Write("note", ticket, text), key, "saved")

    def consequential(self) -> list[tuple[str, str, str]]:
        return sorted(w.key for w in self.writes if w.kind in CONSEQUENTIAL)


def _calendar() -> dict[str, Slot]:
    slots = {}
    for day in range(CALENDAR_DAYS):
        date = NOW.date() + dt.timedelta(days=day)
        for hour in SLOT_HOURS:
            start = dt.datetime.combine(date, dt.time(hour))
            if start > NOW:
                slots[f"V-{start:%m%d-%H}"] = Slot(f"V-{start:%m%d-%H}", start)
    return slots


def _account(rng: random.Random, chat: SupportChat) -> Account:
    delivered = NOW.date() - dt.timedelta(days=rng.randint(5, 120))
    opened = NOW - dt.timedelta(hours=rng.randint(2, 120))
    return Account(
        ticket=chat.ticket,
        name=chat.customer,
        serial=chat.serial,
        sku=chat.product,
        plan=chat.plan,
        delivered=delivered,
        installed=rng.random() < 0.5,
        opened=opened,
        steps=(f"Customer reported {chat.code}.", "Agent sent the instructions from the manual."),
    )


def make_backend(
    customer: Customer,
    seed: int = 0,
    overrides: dict[str, Account] | None = None,
    taken: set[str] | None = None,
) -> Backend:
    """The backend for ``customer``: one account per support chat, a calendar of six days.

    A task replaces the accounts it is about (``overrides``) and decides which slots are taken.
    """
    rng = random.Random(customer.seed * 7919 + seed)
    accounts = {c.ticket: _account(rng, c) for c in customer.chats}
    accounts.update(overrides or {})
    slots = _calendar()
    if taken is None:
        taken = {s for s in slots if rng.random() < 0.3}
    return Backend(customer, accounts, slots, set(taken))
