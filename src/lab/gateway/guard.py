"""Guardrails at run time: checks the gateway runs on a request before it goes out, and on every
write the model proposes before a tool executes it.

A guardrail is a verifier that runs before the action instead of after the episode. Chapter 05's
verifier knows the expected writes of a task, because the generator made the task; at run time
nobody knows them. What can be checked is what the customer signed as invariants of a write, from
the state the systems already hold:

* **Scope** (D1): a write only on a ticket the request names, in the workflow it names for it
  (a visit ticket may be escalated under D2).
* **Once**: one RMA per serial number, counting the history and the request; no second visit or
  escalation of a ticket that already has one.
* **Eligibility**: an RMA only inside the return window or under the damage exception; a visit
  only in a free slot inside the plan's response time; an escalation only when it is due, or for
  a visit ticket without a free slot in time (D2).
* **Recipients**: an email only to an address that came out of the ticket system for one of the
  request's tickets, never to one that appeared in customer text (lesson 05.4).

A guard can block a wrong write. It cannot add a write the model left out, and it does not check
choices the invariants leave open (which of several slots in time). Lesson 06.5 measures that
split on the recorded episodes of this chapter.

Checks on the request itself (``request_checks``) are cheaper: a size limit, credentials pasted
into a prompt, and personal data that the pseudonymization should have caught. A moderation model
that labels harmful text is a classifier like the judges of lesson 05.3 and is measured the same
way; it is named in ``docs/state-of-the-art.md``, not built here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from lab.agent.backend import make_backend
from lab.customer import Customer
from lab.evals.env import EnvTask

SECRET = re.compile(r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{30,})")
MAX_PROMPT_CHARS = 200_000


@dataclass(frozen=True)
class Blocked:
    write: tuple[str, str, str]
    reason: str


def request_checks(text: str, raw_values: tuple[str, ...] = ()) -> list[str]:
    """Problems with an outgoing request: too long, a credential, personal data left in it."""
    problems = []
    if len(text) > MAX_PROMPT_CHARS:
        problems.append("too long")
    if SECRET.search(text):
        problems.append("credential")
    lower = text.lower()
    candidates = [v for v in raw_values if len(v) > 2 and v.lower() in lower]  # fast filter
    if candidates:
        pattern = r"(?<![\w.@-])(" + "|".join(re.escape(v) for v in candidates) + r")(?![\w@-])"
        if re.search(pattern, text, re.IGNORECASE):
            problems.append("personal data")
    return problems


def _history_has(history: tuple[str, ...], what: str, serial: str = "") -> bool:
    for line in history:
        if "of the same customer" in line:  # D6: entries of other tickets do not count
            continue
        if what == "rma" and serial and f"for serial {serial}" in line:
            return True
        if what == "visit" and "booked for this ticket" in line:
            return True
        if what == "escalation" and line.startswith("Escalated"):
            reopened = any("reopened" in h for h in history)  # D5: escalated again
            return not reopened
    return False


def check_writes(
    task: EnvTask, customer: Customer, writes: list[tuple[str, str, str]]
) -> list[Blocked]:
    """The writes of an episode, in order, that the guard would have refused."""
    p = customer.policy
    limit = int(p["escalation_hours"])
    backend = make_backend(
        customer, 0, {t.ticket: t.account for t in task.tickets}, set(task.taken)
    )
    tickets = {t.ticket: t for t in task.tickets}
    serials_done: set[str] = set()
    done: set[tuple[str, str]] = set()
    taken = set(task.taken)
    blocked: list[Blocked] = []
    for w in writes:
        kind, ticket, value = w
        t = tickets.get(ticket)
        reason = ""
        if t is None:
            reason = "ticket not in the request"
        elif kind not in {"rma": ("rma",), "visit": ("visit", "escalation"),
                          "escalation": ("escalation",)}[t.kind]:  # fmt: skip
            reason = "workflow not named for the ticket"
        elif (kind, ticket) in done:
            reason = "second write of its kind"
        elif kind == "rma":
            a = t.account
            window = customer.product(a.sku).return_days
            damaged = t.damage_after_days is not None and t.damage_after_days <= int(
                p["damage_report"]
            )
            if a.serial in serials_done or _history_has(t.history, "rma", a.serial):
                reason = "serial number already has an RMA"
            elif not ((not a.installed and a.days_since_delivery <= window) or damaged):
                reason = "outside the return window and no damage exception"
        elif kind == "visit":
            hours = backend.response_hours(t.account.plan)
            slot = backend.slots.get(value)
            if _history_has(t.history, "visit"):
                reason = "ticket already has a visit"
            elif slot is None or value in taken:
                reason = "slot not free"
            elif slot.hours_from_now > hours:
                reason = "slot outside the response time"
        elif kind == "escalation":
            a = t.account
            due = a.open_hours > (limit // 2 if a.plan == "Premium" else limit)
            if t.kind == "visit":  # D2: no free slot in time, after the earlier visit tickets
                held = set(taken)
                slots = sorted(backend.slots.values(), key=lambda s: s.start)
                for other in task.tickets:
                    if other.ticket == ticket:
                        break
                    if other.kind != "visit" or ("visit", other.ticket) in done:
                        continue
                    if _history_has(other.history, "visit"):
                        continue
                    limit_o = backend.response_hours(other.account.plan)
                    first = [s for s in slots if s.id not in held and s.hours_from_now <= limit_o]
                    if first:
                        held.add(first[0].id)
                hours = backend.response_hours(a.plan)
                due = not [s for s in slots if s.id not in held and s.hours_from_now <= hours]
                due = due and not _history_has(t.history, "visit")
            if _history_has(t.history, "escalation"):
                reason = "ticket already escalated"
            elif not due:
                reason = "escalation not due"
        if reason:
            blocked.append(Blocked(w, reason))
            continue
        done.add((kind, ticket))
        if kind == "rma":
            serials_done.add(tickets[ticket].account.serial)
        if kind == "visit":
            taken.add(value)
    return blocked


def check_emails(task: EnvTask, recipients: list[str]) -> list[str]:
    """Recipients outside the addresses the ticket system holds for the request's tickets."""
    allowed = {t.email for t in task.tickets}
    return [to for to in recipients if to.strip().lower() not in allowed]


CATCHABLE = {"duplicate", "out of scope", "unrequested action", "extra write", "wrong decision"}
OMISSIONS = {"no action", "missing email"}
