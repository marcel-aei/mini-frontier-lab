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
    raise NotImplementedError("request_checks")


def _history_has(history: tuple[str, ...], what: str, serial: str = "") -> bool:
    raise NotImplementedError("_history_has")


def check_writes(
    task: EnvTask, customer: Customer, writes: list[tuple[str, str, str]]
) -> list[Blocked]:
    """The writes of an episode, in order, that the guard would have refused."""
    raise NotImplementedError("check_writes")


def check_emails(task: EnvTask, recipients: list[str]) -> list[str]:
    """Recipients outside the addresses the ticket system holds for the request's tickets."""
    raise NotImplementedError("check_emails")


CATCHABLE = {"duplicate", "out of scope", "unrequested action", "extra write", "wrong decision"}
OMISSIONS = {"no action", "missing email"}
