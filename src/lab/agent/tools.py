"""Tools over the support backend, in two designs, and the skills that explain the workflows.

``support_tools`` are designed for the model: one tool per thing the support team does, results
that state what the workflow needs (days since delivery, hours a ticket is open), errors that say
what to do next, and a guard against a second RMA for the same ticket.

``raw_api_tool`` is the other common design: the existing REST API wrapped as one tool. It is
complete, but the model gets dates instead of durations, plan codes instead of names, all slots
instead of the free ones, and bare status codes as errors. Lesson 04.2 measures the difference on
the same tasks.

``shell_tool`` is a third design: one tool that runs commands of a small command-line program
over the same backend. Its commands return what the designed tools return, in the same units, as
plain text; it differs in shape, not in content. Several commands go into one call, separated by
``;`` or new lines, so a model can read a ticket and its product in one step, and the skills are
a command too. Lesson 04.2 measures whether one generic tool costs fewer tokens and steps than
eight specific ones at the same success rate.

Skills are the workflow instructions, loaded when needed: the system prompt lists a name and one
line for each, ``load_skill`` returns the body. Lesson 04.3 compares that with putting all of it,
and all documents, into the system prompt.
"""

from __future__ import annotations

import json
from typing import Any

from lab.agent.backend import NOW, Backend, BackendError
from lab.clients.tools import FunctionTool, function_tool
from lab.customer import Customer

# --- skills ---------------------------------------------------------------------------------------

SKILL_SUMMARIES = {
    "rma": "returning a unit: when an RMA may be issued",
    "visit": "technician visits: response times per service plan and which slot to book",
    "escalation": "escalating an open ticket to second-level support",
}


def skills(customer: Customer) -> dict[str, str]:
    """The body of each skill, with the customer's own numbers."""
    raise NotImplementedError


def skill_index() -> str:
    raise NotImplementedError


def skill_tool(customer: Customer) -> FunctionTool:
    raise NotImplementedError


# --- tools designed for the model -----------------------------------------------------------


def _date(value) -> str:
    raise NotImplementedError


def support_tools(backend: Backend) -> list[FunctionTool]:
    """One tool per action of the support team. Results carry the numbers the workflows use."""
    raise NotImplementedError


# --- the existing REST API as one tool ------------------------------------------------------

PLAN_CODES = {"Basic": "SB", "Plus": "SP", "Premium": "SX"}
RAW_DESCRIPTION = (
    "Call the support system's REST API. Endpoints: GET /tickets/{id}; GET /products/{sku}; "
    'GET /slots; POST /rmas with body {"ticket", "reason"}; POST /visits with body '
    '{"ticket", "slot"}; POST /tickets/{id}/escalation with body {"summary"}; '
    'POST /tickets/{id}/notes with body {"text"}. Plan codes: SB Basic, SP Plus, SX Premium. '
    "Times are local."
)


def raw_api_tool(backend: Backend) -> FunctionTool:
    """The whole REST API behind one tool, as many integrations start."""
    raise NotImplementedError


# --- one shell-like tool ------------------------------------------------------------------------

SHELL_USAGE = (
    "Run commands of the support system's command-line program. Several commands go into one "
    "call, separated by ';' or new lines; with '&&' the next runs only if the previous one "
    "succeeded. Quote arguments that contain spaces. Commands:\n"
    "  skill NAME                    the instructions of a workflow skill\n"
    "  ticket TICKET                 the ticket with its account: plan, product, delivery, "
    "installation, hours open, steps taken\n"
    "  product SKU                   return window in days, warranty in years\n"
    "  slots --within HOURS          free technician slots starting within HOURS, earliest first\n"
    "  book TICKET SLOT              book a technician visit\n"
    "  rma TICKET REASON             issue a return authorization (at most one per ticket)\n"
    "  escalate TICKET SUMMARY       escalate to second-level support\n"
    "  note TICKET TEXT              add an internal note"
)


def _lines(value: Any) -> str:
    """A tool result as plain text: one ``key: value`` per line, one row per list item."""
    if isinstance(value, dict):
        return "\n".join(
            f"{k}: {'; '.join(map(str, v)) if isinstance(v, list) else v}" for k, v in value.items()
        )
    if isinstance(value, list) and value:
        rows = [list(value[0])] + [list(map(str, row.values())) for row in value]
        return "\n".join("  ".join(row) for row in rows)
    return str(value)


def _commands(text: str) -> list[tuple[str, str]]:
    """Split a command line at ``;``, new lines and ``&&`` outside quotes: (separator before the
    command, the command)."""
    out, current, quote, sep, i = [], "", "", ";", 0
    while i < len(text):
        ch = text[i]
        if quote:
            quote = "" if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch in ";\n" or text.startswith("&&", i):
            out.append((sep, current))
            sep, current = ("&&", "") if ch == "&" else (";", "")
            i += 2 if ch == "&" else 1
            continue
        current += ch
        i += 1
    out.append((sep, current))
    return [(sep, c.strip()) for sep, c in out if c.strip()]


def shell_tool(backend: Backend, customer: Customer) -> FunctionTool:
    """The designed tools and the skills behind one command-line tool (``SHELL_USAGE``)."""
    import shlex

    tools = {t.name: t.fn for t in support_tools(backend)}
    bodies = skills(customer)
    writes = {"rma": "create_rma", "escalate": "escalate_ticket", "note": "add_note"}

    def one(words: list[str]) -> str:
        name, args = (words[0], words[1:]) if words else ("", [])
        if name == "skill" and len(args) == 1 and args[0] in bodies:
            return bodies[args[0]]
        if name == "ticket" and len(args) == 1:
            return _lines(tools["get_ticket"](args[0]))
        if name == "product" and len(args) == 1:
            return _lines(tools["get_product"](args[0]))
        if name == "slots" and len(args) == 2 and args[0] == "--within" and args[1].isdigit():
            return _lines(tools["list_free_slots"](int(args[1])))
        if name == "book" and len(args) == 2:
            return tools["book_visit"](args[0], args[1])
        if name in writes and len(args) >= 2:
            return tools[writes[name]](args[0], " ".join(args[1:]))
        known = "skill, ticket, product, slots, book, rma, escalate, note"
        raise ValueError(f"cannot run {' '.join(words)!r}; the commands are {known}")

    @function_tool("shell", SHELL_USAGE, {"command": {"type": "string"}})
    def shell(command: str) -> str:
        out, failed = [], False
        for sep, line in _commands(command):
            if sep == "&&" and failed:
                continue
            try:
                out.append(one(shlex.split(line)))
                failed = False
            except (ValueError, LookupError, BackendError) as exc:
                text = str(exc).replace("Call list_free_slots", "Run 'slots --within HOURS'")
                out.append(f"error: {text}")
                failed = True
        return "\n\n".join(out) or "(no command)"

    return shell


def now_line() -> str:
    raise NotImplementedError
