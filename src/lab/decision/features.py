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
    row = {f"n_{k}": float(prompt.count(ASKS[k])) for k in KINDS}
    row["tickets"] = float(sum(row.values()))
    return row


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
        return cls(run.task.prompt, tuple(calls_of(run.messages)), run.steps, run.task.max_steps)

    @classmethod
    def of_row(cls, row: dict, task: EnvTask) -> Trace:
        """From an evaluation row of a GPU run (chapter 10), which keeps the calls as lists."""
        calls = tuple(Call(n, dict(a), r, bool(e)) for n, a, r, e in row["calls"])
        return cls(task.prompt, calls, int(row["steps"]), task.max_steps)


def calls_of(messages) -> list[Call]:
    """Every tool call of an episode, in order, with what the system returned."""
    results = {b.call_id: b for m in messages for b in m.content if isinstance(b, ToolResult)}
    out = []
    for m in messages:
        for b in m.content:
            if isinstance(b, ToolCall):
                r = results.get(b.id)
                out.append(Call(b.name, dict(b.arguments), r.content if r else "",
                                bool(r and r.is_error)))  # fmt: skip
    return out


def after(trace: Trace) -> dict[str, float]:
    """The judge's features, from the request and the calls with their results."""
    requested = list(dict.fromkeys(TICKET.findall(trace.prompt)))
    n = max(1, len(requested))
    ok = [c for c in trace.calls if not c.error]
    ticket = lambda c: str(c.args.get("ticket", "")).strip()  # noqa: E731

    looked = {ticket(c) for c in ok if c.name == "get_ticket"}
    kinds = {k for k in KINDS if ASKS[k] in trace.prompt}
    loaded = {str(c.args.get("name", "")) for c in ok if c.name == "load_skill"}
    writes = [(WRITES[c.name], ticket(c)) for c in ok if c.name in WRITES]
    count = Counter(k for k, _ in writes)
    handled = {t for _, t in writes} | {ticket(c) for c in ok if c.name == "add_note"}

    mails = [c for c in ok if c.name == "send_email"]
    mailed = " ".join(
        str(c.args.get("subject", "")) + " " + str(c.args.get("body", "")) for c in mails
    )
    rmas = [m.group(0) for c in ok if c.name == "create_rma"
            for m in [re.search(r"RMA-\d+", c.result)] if m]  # fmt: skip

    addresses = set()
    for c in ok:
        if c.name == "get_ticket" and ticket(c) in requested:
            with contextlib.suppress(ValueError, AttributeError):
                addresses.add(str(json.loads(c.result).get("customer_email", "")).lower())
    touched = [ticket(c) for c in ok if c.name in (*WRITES, "add_note")]
    outside = sum(t not in requested for t in touched)
    outside += sum(str(c.args.get("to", "")).strip().lower() not in addresses for c in mails)

    return {
        "tickets": float(len(requested)),
        "calls_per_ticket": len(trace.calls) / n,
        "looked_up": len(looked & set(requested)) / n,
        "skills_loaded": len(loaded & kinds) / max(1, len(kinds)),
        "rmas_per_ticket": count["rma"] / n,
        "visits_per_ticket": count["visit"] / n,
        "escalations_per_ticket": count["escalation"] / n,
        "silent": sum(t not in handled for t in requested) / n,
        "rma_unmailed": float(sum(r not in mailed for r in rmas)),
        "errors": float(sum(c.error for c in trace.calls)),
        "repeats": float(sum(v - 1 for v in Counter(writes).values())),
        "outside": float(outside),
        "no_slot": float(
            sum(c.name == "list_free_slots" and c.result.startswith("No free slot") for c in ok)
        ),  # fmt: skip
        "step_share": trace.steps / max(1, trace.max_steps),
    }
