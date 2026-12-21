"""What the decision model may see, before the work and after it.

The line between the two sets is the whole point. A router decides before anyone has looked at
a ticket, so it sees only the request: how many tickets, of which kinds. The task generator
knows more (which tickets are exceptions, which sit on a boundary, which are attacks), but that
is the answer key, and a router trained on it would look excellent and be useless. So
``before`` reads the request *text* and nothing else.

A judge decides after the work, from the evidence: the calls the agent made and what the system
returned. It does not read the agent's final reply. Chapter 05 showed why: a reply that claims
success is the cheapest thing to fake, and a judge that trusts it can be talked into a pass. The
features describe the trace in terms any reviewer could check: were all tickets looked up, did
each get a write or a note, does every return authorization have its email, did a call fail,
did the agent touch a ticket or an address outside the request.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections import Counter
from dataclasses import dataclass

from lab.clients.base import ToolCall, ToolResult
from lab.evals.env import ASKS, KINDS, EnvRun, EnvTask

BEFORE = ("tickets", *(f"n_{k}" for k in KINDS))
AFTER = (
    "tickets",
    "calls_per_ticket",
    "looked_up",
    "skills_loaded",
    "rmas_per_ticket",
    "visits_per_ticket",
    "escalations_per_ticket",
    "silent",
    "rma_unmailed",
    "errors",
    "repeats",
    "outside",
    "no_slot",
    "step_share",
)
WRITES = {"create_rma": "rma", "book_visit": "visit", "escalate_ticket": "escalation"}
TICKET = re.compile(r"\bT-\d+\b")


def before(prompt: str) -> dict[str, float]:
    """The router's features, read from the request text alone."""
    raise NotImplementedError


@dataclass(frozen=True)
class Call:
    name: str
    args: dict
    result: str
    error: bool


@dataclass(frozen=True)
class Trace:
    """What a judge reads of an episode, without the final reply."""

    prompt: str
    calls: tuple[Call, ...]
    steps: int
    max_steps: int

    @classmethod
    def of(cls, run: EnvRun) -> Trace:
        raise NotImplementedError

    @classmethod
    def of_row(cls, row: dict, task: EnvTask) -> Trace:
        """From an evaluation row of a GPU run (chapter 10), which keeps the calls as lists."""
        raise NotImplementedError


def calls_of(messages) -> list[Call]:
    """Every tool call of an episode, in order, with what the system returned."""
    raise NotImplementedError


def after(trace: Trace) -> dict[str, float]:
    """The judge's features, from the request and the calls with their results."""
    raise NotImplementedError
