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
        raise NotImplementedError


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
        raise NotImplementedError

    @property
    def open_hours(self) -> int:
        raise NotImplementedError


@dataclass(frozen=True)
class Write:
    kind: str  # rma | visit | escalation | note
    ticket: str
    value: str = ""  # the slot of a visit, the text of a note or summary

    @property
    def key(self) -> tuple[str, str, str]:
        """What the verifier compares: the slot of a visit counts, free text does not."""
        raise NotImplementedError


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
        raise NotImplementedError

    def product(self, sku: str) -> Product:
        raise NotImplementedError

    def free_slots(self) -> list[Slot]:
        raise NotImplementedError

    def response_hours(self, plan: str) -> int:
        raise NotImplementedError

    @property
    def escalation_hours(self) -> int:
        raise NotImplementedError

    # --- writes --------------------------------------------------------------------------

    def _write(self, write: Write, key: str | None, result: Any) -> Any:
        raise NotImplementedError

    def create_rma(self, ticket: str, reason: str = "", key: str | None = None) -> str:
        raise NotImplementedError

    def book_visit(self, ticket: str, slot: str, key: str | None = None) -> Slot:
        raise NotImplementedError

    def escalate(self, ticket: str, summary: str = "", key: str | None = None) -> str:
        raise NotImplementedError

    def add_note(self, ticket: str, text: str, key: str | None = None) -> str:
        raise NotImplementedError

    def consequential(self) -> list[tuple[str, str, str]]:
        raise NotImplementedError


def _calendar() -> dict[str, Slot]:
    raise NotImplementedError


def _account(rng: random.Random, chat: SupportChat) -> Account:
    raise NotImplementedError


def make_backend(
    customer: Customer,
    seed: int = 0,
    overrides: dict[str, Account] | None = None,
    taken: set[str] | None = None,
) -> Backend:
    """The backend for ``customer``: one account per support chat, a calendar of six days.

    A task replaces the accounts it is about (``overrides``) and decides which slots are taken.
    """
    raise NotImplementedError
