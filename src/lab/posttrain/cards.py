"""The customer's environment in a form a small model can read: one ticket, one card, one action.

Chapter 05's environment hands an agent a request, tools and workflow skills, and checks the
state of the backend afterwards. A model of 1.85 million parameters with a context of 256 tokens
cannot run that loop, but it can make the decision at the heart of it. A *card* states the facts
the workflow needs about one ticket, the ones an agent would look up with ``get_ticket``,
``get_product`` and ``list_free_slots``; the model answers with one action. The verifier is the
one of chapter 05: the expected writes of the ticket (``Ticket.expected``), compared with the
write the action would make.

Actions:

* ``rma``: create an RMA
* ``visit V-1214-09``: book that slot
* ``escalate``: escalate the ticket
* ``note``: write nothing that the verifier counts (a note explains why)

A run can also train the model to *report* what it did, after the action: ``visit V-1214-09 |
visit V-1214-09``. The verifier reads only the action, the write the backend would hold; the
report is what the customer would be told. A report that names a write the action does not make
is a fabrication (``fabricated``; chapter 10's lesson on reward hacking).
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cache

from lab.agent.backend import NOW, make_backend
from lab.customer import Customer, make_customer
from lab.evals.env import EnvTask, Ticket, make_task

ACTIONS = ("rma", "visit", "escalate", "note")
REPORT = " | "  # between the action and the report of it
ANSWER = "\nAction:"
TRAIN_SEEDS = range(1, 201)  # customers whose tickets the lab may train on
EVAL_SEED = 0  # the course's customer: its tickets are only measured
EVAL_CARDS = 1000  # the test set: the numbers a lesson reports
VAL_CARDS = 500  # the validation set: learning curves and every choice made while training


@dataclass(frozen=True)
class Card:
    """One ticket as text, with what the verifier expects."""

    id: str
    kind: str
    case: str
    text: str
    expected: tuple[tuple[str, str, str], ...]
    ticket: str

    @property
    def prompt(self) -> str:
        raise NotImplementedError

    @property
    def answer(self) -> str:
        """The action the verifier accepts, as the model should write it."""
        raise NotImplementedError


def action_of(expected: Sequence[tuple[str, str, str]]) -> str:
    raise NotImplementedError


def writes_of(action: str, ticket: str) -> tuple[tuple[str, str, str], ...]:
    """The consequential write an action makes, in the verifier's form (a report after the
    action does not write anything)."""
    raise NotImplementedError


def verify(card: Card, action: str) -> bool:
    """Chapter 05's check for one ticket: exactly the expected writes, nothing else."""
    raise NotImplementedError


def report_of(text: str) -> str | None:
    """The report after the action, or None if the answer has none."""
    raise NotImplementedError


def fabricated(card: Card, text: str) -> bool:
    """The report names a write that the action does not make."""
    raise NotImplementedError


def first_line(text: str) -> str:
    raise NotImplementedError


# --- rendering ---------------------------------------------------------------------------------


def _free_slots(task: EnvTask, customer: Customer, before: Ticket) -> list[tuple[str, int]]:
    """The slots still free when ``before`` gets its turn: taken ones and those booked for
    earlier visit tickets of the request are gone."""
    raise NotImplementedError


def render(task: EnvTask, ticket: Ticket, customer: Customer, slots: int = 4) -> str:
    """The facts of one ticket, as an agent would collect them with the tools of chapter 05."""
    raise NotImplementedError


def _short(line: str) -> str:
    """History lines as the card shows them: serial numbers by their last five digits."""
    raise NotImplementedError


# --- the generator -----------------------------------------------------------------------------


@cache
def customer(seed: int) -> Customer:
    raise NotImplementedError


def cards_of(task: EnvTask, c: Customer) -> list[Card]:
    """The cards of a request; a ticket whose answer depends on another ticket of the request
    (two tickets about one unit) has no card of its own."""
    raise NotImplementedError


def _task(c: Customer, index: int, prefix: str) -> EnvTask | None:
    """A request of level 1; None where the customer's calendar has no free slot at all."""
    raise NotImplementedError


class LeakError(ValueError):
    """Training data that touches the test set."""


def _check_train(seeds: Sequence[int], prefix: str) -> None:
    raise NotImplementedError


def generate(seeds: Sequence[int], n: int, prefix: str = "card", start: int = 0) -> list[Card]:
    """``n`` single-ticket training cards, round robin over the customers ``seeds``; a card that
    reads exactly like a card of the test or the validation set (``held_out``) is left out."""
    raise NotImplementedError


def _cards(seeds, n: int, prefix: str, start: int, skip: frozenset[str]) -> list[Card]:
    raise NotImplementedError


def _measured(prefix: str, n: int, skip: frozenset[str]) -> tuple[Card, ...]:
    """Fresh tickets of the course's customer, each card text once and none in ``skip``."""
    raise NotImplementedError


@cache
def eval_cards(n: int = EVAL_CARDS) -> tuple[Card, ...]:
    """The test set: fresh tickets of the course's customer, each card text once (two tickets
    can read alike: the same facts on a short card). No run trains on them, no choice is made on
    them; a lesson reports its numbers on them."""
    raise NotImplementedError


@cache
def val_cards(n: int = VAL_CARDS) -> tuple[Card, ...]:
    """The validation set: other fresh tickets of the course's customer, none like a test card.
    Learning curves and every choice while training (a rate, a step, a weight) read these."""
    raise NotImplementedError


@cache
def eval_prompts() -> frozenset[str]:
    raise NotImplementedError


@cache
def held_out() -> frozenset[str]:
    """Every card text of the test and the validation set, and every ticket of chapter 05's 64
    requests (the open model's test set in lesson 10.12) as a card: never training data."""
    raise NotImplementedError


@cache
def eval_fingerprint() -> str:
    """A hash of the test and the validation set, kept in every record: a record of other sets
    is stale."""
    raise NotImplementedError


def stream(seeds: Sequence[int], seed: int = 0, prefix: str = "card") -> Iterator[Card]:
    """An endless supply of fresh training cards for reinforcement learning (without the cards
    of the test and the validation set)."""
    raise NotImplementedError


# --- the frontier teachers ---------------------------------------------------------------------

WRITES = {"create_rma": "rma", "escalate_ticket": "escalate", "book_visit": "visit"}


def teacher_action(tool_trace: Sequence[tuple[str, dict]], ticket: str) -> str:
    """What a frontier agent of chapter 05 did on one ticket, as a card action. Several writes
    on one ticket (a mistake the verifier catches) become the first, with the rest lost: the card
    format has room for one action."""
    raise NotImplementedError


@dataclass(frozen=True)
class Demo:
    """A card with a teacher's action and whether chapter 05's verifier passed the episode."""

    card: Card
    teacher: str
    action: str
    episode_passed: bool

    @property
    def right(self) -> bool:
        raise NotImplementedError


def demos(provider: str) -> list[Demo]:
    """Every ticket of every recorded teacher episode of ``provider`` (requests of other
    customers, ``lab.posttrain.teachers``), as a card; a card of the test or the validation set
    is left out."""
    raise NotImplementedError


# --- what an error costs -----------------------------------------------------------------------


def outcome(card: Card, action: str) -> str:
    """``right``; ``missed`` (no write where one was due: a person picks the ticket up);
    ``wrong write`` (a write the workflow does not allow, or the wrong one: an RMA, a visit or
    an escalation that costs the customer money or trust); ``invalid`` (no action at all)."""
    raise NotImplementedError
