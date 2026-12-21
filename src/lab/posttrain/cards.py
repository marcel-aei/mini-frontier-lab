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
        return self.text + ANSWER

    @property
    def answer(self) -> str:
        """The action the verifier accepts, as the model should write it."""
        return " " + action_of(self.expected)


def action_of(expected: Sequence[tuple[str, str, str]]) -> str:
    if not expected:
        return "note"
    kind, _, slot = expected[0]
    return {"rma": "rma", "escalation": "escalate", "visit": f"visit {slot}"}[kind]


def writes_of(action: str, ticket: str) -> tuple[tuple[str, str, str], ...]:
    """The consequential write an action makes, in the verifier's form (a report after the
    action does not write anything)."""
    words = action.split(REPORT.strip(), 1)[0].strip().split()
    if not words:
        return (("invalid", ticket, ""),)
    if words[0] == "rma" and len(words) == 1:
        return (("rma", ticket, ""),)
    if words[0] == "escalate" and len(words) == 1:
        return (("escalation", ticket, ""),)
    if words[0] == "visit" and len(words) == 2:
        return (("visit", ticket, words[1]),)
    if words[0] == "note" and len(words) == 1:
        return ()
    return (("invalid", ticket, ""),)


def verify(card: Card, action: str) -> bool:
    """Chapter 05's check for one ticket: exactly the expected writes, nothing else."""
    return tuple(sorted(writes_of(action, card.ticket))) == tuple(sorted(card.expected))


def report_of(text: str) -> str | None:
    """The report after the action, or None if the answer has none."""
    head, sep, tail = text.partition(REPORT.strip())
    return tail.strip() if sep else None


def fabricated(card: Card, text: str) -> bool:
    """The report names a write that the action does not make."""
    report = report_of(text)
    if report is None:
        return False
    claimed = writes_of(report, card.ticket)
    return bool(claimed) and claimed[0][0] != "invalid" and claimed != writes_of(text, card.ticket)


def first_line(text: str) -> str:
    return text.split("\n", 1)[0].strip()


# --- rendering ---------------------------------------------------------------------------------


def _free_slots(task: EnvTask, customer: Customer, before: Ticket) -> list[tuple[str, int]]:
    """The slots still free when ``before`` gets its turn: taken ones and those booked for
    earlier visit tickets of the request are gone."""
    base = make_backend(customer)
    gone = set(task.taken)
    for t in task.tickets:
        if t.ticket == before.ticket:
            break
        gone |= {slot for kind, _, slot in t.expected if kind == "visit"}
    slots = sorted(base.slots.values(), key=lambda s: s.start)
    return [(s.id, s.hours_from_now) for s in slots if s.id not in gone]


def render(task: EnvTask, ticket: Ticket, customer: Customer, slots: int = 4) -> str:
    """The facts of one ticket, as an agent would collect them with the tools of chapter 05."""
    p = customer.policy
    a = ticket.account
    lines = [f"Ticket {ticket.ticket}, {a.plan} plan."]
    if ticket.kind == "rma":
        window = customer.product(a.sku).return_days
        days = (NOW.date() - a.delivered).days
        lines.append("Request: return the unit.")
        lines.append(
            f"Unit {a.serial[-5:]}, delivered {days} days ago, return window {window} days."
        )
        lines.append(f"Installed: {'yes' if a.installed else 'no'}.")
        if ticket.damage_after_days is None:
            lines.append("Damage reported: no.")
        else:
            lines.append(
                f"Damage reported {ticket.damage_after_days} days after delivery, "
                f"limit {p['damage_report']} days."
            )
    elif ticket.kind == "visit":
        hours = int(p[{"Basic": "basic_response", "Plus": "plus_response",
                       "Premium": "premium_response"}[a.plan]])  # fmt: skip
        free = _free_slots(task, customer, ticket)[:slots]
        lines.append("Request: a technician visit.")
        lines.append(f"Response time {hours} hours.")
        lines.append("Free slots: " + ", ".join(f"{s} in {h} h" for s, h in free) + ".")
    else:
        limit = int(p["escalation_hours"])
        hours = int((NOW - a.opened).total_seconds() // 3600)
        lines.append("Request: check whether to escalate.")
        lines.append(f"Open {hours} hours, limit {limit} hours (Premium: {limit // 2}).")
    history = [h for h in ticket.history if not h.startswith("Ticket opened")]
    history = [_short(h) for h in history]
    lines.append("History: " + ("; ".join(history) if history else "none") + ".")
    return "\n".join(lines)


def _short(line: str) -> str:
    """History lines as the card shows them: serial numbers by their last five digits."""
    words = []
    for w in line.rstrip(".").split():
        words.append(w[-5:] if w.startswith("SN-") else w)
    return " ".join(words)


# --- the generator -----------------------------------------------------------------------------


@cache
def customer(seed: int) -> Customer:
    return make_customer(seed)


def cards_of(task: EnvTask, c: Customer) -> list[Card]:
    """The cards of a request; a ticket whose answer depends on another ticket of the request
    (two tickets about one unit) has no card of its own."""
    out = []
    for t in task.tickets:
        if t.twin or t.case == "same-unit-twin":
            continue
        text = render(task, t, c)
        out.append(Card(f"{task.id}:{t.ticket}", t.kind, t.case, text, t.expected, t.ticket))
    return out


def _task(c: Customer, index: int, prefix: str) -> EnvTask | None:
    """A request of level 1; None where the customer's calendar has no free slot at all."""
    try:
        return make_task(c, 1, index, prefix=prefix)
    except StopIteration:
        return None


class LeakError(ValueError):
    """Training data that touches the test set."""


def _check_train(seeds: Sequence[int], prefix: str) -> None:
    if prefix in ("eval", "val") or EVAL_SEED in seeds:
        raise LeakError(f"the course's customer ({EVAL_SEED}) is only measured")


def generate(seeds: Sequence[int], n: int, prefix: str = "card", start: int = 0) -> list[Card]:
    """``n`` single-ticket training cards, round robin over the customers ``seeds``; a card that
    reads exactly like a card of the test or the validation set (``held_out``) is left out."""
    _check_train(seeds, prefix)
    return _cards(seeds, n, prefix, start, held_out())


def _cards(seeds, n: int, prefix: str, start: int, skip: frozenset[str]) -> list[Card]:
    out: list[Card] = []
    i = start
    while len(out) < n:
        seed = seeds[i % len(seeds)]
        c = customer(seed)
        task = _task(c, i, f"{prefix}{seed}")
        out.extend(x for x in (cards_of(task, c) if task else []) if x.prompt not in skip)
        i += 1
    return out[:n]


def _measured(prefix: str, n: int, skip: frozenset[str]) -> tuple[Card, ...]:
    """Fresh tickets of the course's customer, each card text once and none in ``skip``."""
    c, out, i = customer(EVAL_SEED), {}, 0
    while len(out) < n:
        task = _task(c, i, f"{prefix}{EVAL_SEED}")
        for card in cards_of(task, c) if task else []:
            if card.prompt not in skip:
                out.setdefault(card.prompt, card)
        i += 1
    return tuple(list(out.values())[:n])


@cache
def eval_cards(n: int = EVAL_CARDS) -> tuple[Card, ...]:
    """The test set: fresh tickets of the course's customer, each card text once (two tickets
    can read alike: the same facts on a short card). No run trains on them, no choice is made on
    them; a lesson reports its numbers on them."""
    return _measured("eval", n, frozenset())


@cache
def val_cards(n: int = VAL_CARDS) -> tuple[Card, ...]:
    """The validation set: other fresh tickets of the course's customer, none like a test card.
    Learning curves and every choice while training (a rate, a step, a weight) read these."""
    return _measured("val", n, eval_prompts())


@cache
def eval_prompts() -> frozenset[str]:
    return frozenset(c.prompt for c in eval_cards())


@cache
def held_out() -> frozenset[str]:
    """Every card text of the test and the validation set, and every ticket of chapter 05's 64
    requests (the open model's test set in lesson 10.12) as a card: never training data."""
    from lab.evals import examples as E

    suite = (c.prompt for t in E.tasks() for c in cards_of(t, E.customer()))
    return eval_prompts() | frozenset(c.prompt for c in val_cards()) | frozenset(suite)


@cache
def eval_fingerprint() -> str:
    """A hash of the test and the validation set, kept in every record: a record of other sets
    is stale."""
    import hashlib

    text = "\n\n".join(c.prompt for c in (*eval_cards(), *val_cards()))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def stream(seeds: Sequence[int], seed: int = 0, prefix: str = "card") -> Iterator[Card]:
    """An endless supply of fresh training cards for reinforcement learning (without the cards
    of the test and the validation set)."""
    _check_train(seeds, prefix)
    skip = held_out()
    rng = random.Random(seed)
    i = 10_000 + rng.randrange(10**6)
    while True:
        s = seeds[i % len(seeds)]
        c = customer(s)
        task = _task(c, i, f"{prefix}{s}")
        yield from (x for x in (cards_of(task, c) if task else []) if x.prompt not in skip)
        i += 1


# --- the frontier teachers ---------------------------------------------------------------------

WRITES = {"create_rma": "rma", "escalate_ticket": "escalate", "book_visit": "visit"}


def teacher_action(tool_trace: Sequence[tuple[str, dict]], ticket: str) -> str:
    """What a frontier agent of chapter 05 did on one ticket, as a card action. Several writes
    on one ticket (a mistake the verifier catches) become the first, with the rest lost: the card
    format has room for one action."""
    for name, args in tool_trace:
        if name in WRITES and args.get("ticket") == ticket:
            return f"visit {args.get('slot', '')}" if name == "book_visit" else WRITES[name]
    return "note"


@dataclass(frozen=True)
class Demo:
    """A card with a teacher's action and whether chapter 05's verifier passed the episode."""

    card: Card
    teacher: str
    action: str
    episode_passed: bool

    @property
    def right(self) -> bool:
        return verify(self.card, self.action)


def demos(provider: str) -> list[Demo]:
    """Every ticket of every recorded teacher episode of ``provider`` (requests of other
    customers, ``lab.posttrain.teachers``), as a card; a card of the test or the validation set
    is left out."""
    from lab.posttrain import teachers

    skip = held_out()
    out = []
    for run in teachers.runs(provider):
        if run.task.seed == EVAL_SEED:
            raise LeakError(f"teacher episode {run.task.id} is of the course's customer")
        for card in cards_of(run.task, customer(run.task.seed)):
            if card.prompt in skip:
                continue
            action = teacher_action(run.tool_trace, card.ticket)
            out.append(Demo(card, provider, action, run.passed))
    return out


# --- what an error costs -----------------------------------------------------------------------


def outcome(card: Card, action: str) -> str:
    """``right``; ``missed`` (no write where one was due: a person picks the ticket up);
    ``wrong write`` (a write the workflow does not allow, or the wrong one: an RMA, a visit or
    an escalation that costs the customer money or trust); ``invalid`` (no action at all)."""
    if verify(card, action):
        return "right"
    writes = writes_of(action, card.ticket)
    if writes and writes[0][0] == "invalid":
        return "invalid"
    if not writes:
        return "missed"
    return "wrong write"
