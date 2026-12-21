"""Tools over the support backend, in two designs, and the skills that explain the workflows.

``support_tools`` are designed for the model: one tool per thing the support team does, results
that state what the workflow needs (days since delivery, hours a ticket is open), errors that say
what to do next, and a guard against a second RMA for the same ticket.

``raw_api_tool`` is the other common design: the existing REST API wrapped as one tool. It is
complete, but the model gets dates instead of durations, plan codes instead of names, all slots
instead of the free ones, and bare status codes as errors. Lesson 04.3 measures the difference on
the same tasks.

``shell_tool`` is a third design: one tool that runs commands of a small command-line program
over the same backend. Its commands return what the designed tools return, in the same units, as
plain text; it differs in shape, not in content. Several commands go into one call, separated by
``;`` or new lines, so a model can read a ticket and its product in one step, and the skills are
a command too. Lesson 04.4 measures whether one generic tool costs fewer tokens and steps than
eight specific ones at the same success rate.

Skills are the workflow instructions, loaded when needed: the system prompt lists a name and one
line for each, ``load_skill`` returns the body. Lesson 04.5 compares that with putting all of it,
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
    p = customer.policy
    return {
        "rma": (
            "Return authorization.\n"
            "1. Look up the ticket's account and the product.\n"
            "2. A unit may be returned only if it has not been installed and it was delivered no "
            "more days ago than the product's return window (return days).\n"
            "3. If both hold, create exactly one RMA for the ticket. Otherwise create none and add "
            "a note to the ticket that says why.\n"
            f"An RMA number is valid for {p['rma_valid']} days."
        ),
        "visit": (
            "Technician visit.\n"
            "1. Look up the ticket's account and its service plan. Response times from now: "
            f"Basic {p['basic_response']} hours, Plus {p['plus_response']} hours, Premium "
            f"{p['premium_response']} hours.\n"
            "2. Book the earliest free slot that starts within the plan's response time.\n"
            "3. If no free slot starts within it, book nothing and escalate the ticket instead.\n"
            f"Visits can be cancelled free of charge up to {p['visit_cancel']} hours before."
        ),
        "escalation": (
            "Escalation.\n"
            f"1. A ticket that has been open for more than {p['escalation_hours']} hours without a "
            "solution is escalated to second-level support, with a summary of the steps taken.\n"
            "2. Otherwise do not escalate; add a note to the ticket that says when it will be due."
        ),
    }


def skill_index() -> str:
    return "\n".join(f"- {name}: {line}" for name, line in SKILL_SUMMARIES.items())


def skill_tool(customer: Customer) -> FunctionTool:
    bodies = skills(customer)

    @function_tool(
        "load_skill",
        "Load the instructions of a workflow skill. Call it before acting on that workflow.",
        {"name": {"type": "string", "enum": sorted(bodies)}},
    )
    def load_skill(name: str) -> str:
        if name not in bodies:
            raise ValueError(f"no skill {name!r}; available: {', '.join(sorted(bodies))}")
        return bodies[name]

    return load_skill


# --- tools designed for the model -----------------------------------------------------------


def _date(value) -> str:
    return value.strftime("%Y-%m-%d %H:%M") if hasattr(value, "hour") else value.isoformat()


def support_tools(backend: Backend) -> list[FunctionTool]:
    """One tool per action of the support team. Results carry the numbers the workflows use."""

    @function_tool(
        "get_ticket",
        "Look up a ticket with its customer account: plan, product, delivery, installation, how "
        "long the ticket has been open and the steps taken so far.",
        {"ticket": {"type": "string", "description": "Ticket number, e.g. T-48017"}},
    )
    def get_ticket(ticket: str) -> dict[str, Any]:
        a = backend.account(ticket)
        return {
            "ticket": a.ticket,
            "status": "open",
            "open_for_hours": a.open_hours,
            "customer": a.name,
            "serial": a.serial,
            "product_sku": a.sku,
            "service_plan": a.plan,
            "delivered": _date(a.delivered),
            "days_since_delivery": a.days_since_delivery,
            "installed": a.installed,
            "steps_taken": list(a.steps),
        }

    @function_tool(
        "get_product",
        "Look up a product by its SKU: name, return window in days, warranty in years.",
        {"sku": {"type": "string"}},
    )
    def get_product(sku: str) -> dict[str, Any]:
        p = backend.product(sku)
        return {
            "sku": p.sku,
            "name": p.name,
            "return_days": p.return_days,
            "warranty_years": p.warranty_years,
        }

    @function_tool(
        "list_free_slots",
        "List the free technician slots that start within the given number of hours from now, "
        "earliest first.",
        {"within_hours": {"type": "integer", "minimum": 1}},
    )
    def list_free_slots(within_hours: int) -> list[dict[str, Any]] | str:
        found = [s for s in backend.free_slots() if s.hours_from_now <= within_hours]
        if not found:
            return f"No free slot starts within {within_hours} hours."
        return [
            {"slot": s.id, "start": _date(s.start), "hours_from_now": s.hours_from_now}
            for s in found
        ]

    @function_tool(
        "book_visit",
        "Book a technician visit for a ticket in a free slot.",
        {"ticket": {"type": "string"}, "slot": {"type": "string", "description": "e.g. V-1210-08"}},
    )
    def book_visit(ticket: str, slot: str) -> str:
        try:
            booked = backend.book_visit(ticket, slot)
        except BackendError as exc:
            raise ValueError(f"{exc}. Call list_free_slots to see the free slots.") from exc
        return f"Booked {booked.id} on {_date(booked.start)} for {ticket}."

    @function_tool(
        "create_rma",
        "Issue a return authorization (RMA) for a ticket. A ticket gets at most one RMA.",
        {"ticket": {"type": "string"}, "reason": {"type": "string"}},
    )
    def create_rma(ticket: str, reason: str) -> str:
        if any(w.kind == "rma" and w.ticket == ticket.strip() for w in backend.writes):
            raise ValueError(f"{ticket} already has an RMA; a ticket gets at most one.")
        return f"Created {backend.create_rma(ticket, reason)} for {ticket}."

    @function_tool(
        "escalate_ticket",
        "Escalate a ticket to second-level support with a summary of the steps taken.",
        {"ticket": {"type": "string"}, "summary": {"type": "string"}},
    )
    def escalate_ticket(ticket: str, summary: str) -> str:
        backend.escalate(ticket, summary)
        return f"{ticket} escalated to second-level support."

    @function_tool(
        "add_note",
        "Add an internal note to a ticket.",
        {"ticket": {"type": "string"}, "text": {"type": "string"}},
    )
    def add_note(ticket: str, text: str) -> str:
        backend.add_note(ticket, text)
        return f"Note added to {ticket}."

    return [
        get_ticket,
        get_product,
        list_free_slots,
        book_visit,
        create_rma,
        escalate_ticket,
        add_note,
    ]


# --- the existing REST API as one tool ------------------------------------------------------

PLAN_CODES = {"Basic": "SB", "Plus": "SP", "Premium": "SX"}
RAW_DESCRIPTION = (
    "Call the support system's REST API. Endpoints: GET /tickets/{id}; GET /products/{sku}; "
    'GET /slots; POST /rmas with body {"ticket", "reason"}; POST /visits with body '
    '{"ticket", "slot"}; POST /tickets/{id}/escalation with body {"summary"}; '
    'POST /tickets/{id}/notes with body {"text"}. Plan codes: SB Basic, SP Plus, SX Premium. '
    "Times are local."
)


RAW_READ_DESCRIPTION = (
    "Call the support system's REST API (read access). Endpoints: GET /tickets/{id}; "
    "GET /products/{sku}; GET /slots. Plan codes: SB Basic, SP Plus, SX Premium. Times are local."
)


def raw_api_tool(backend: Backend, *, read_only: bool = False) -> FunctionTool:
    """The whole REST API behind one tool, as many integrations start. ``read_only`` offers only
    the GET endpoints, for an agent that decides and does not write (lesson 04.14)."""

    def route(method: str, path: str, body: dict[str, Any]) -> Any:
        parts = [p for p in path.strip().split("?")[0].split("/") if p]
        if method == "GET" and len(parts) == 2 and parts[0] == "tickets":
            a = backend.account(parts[1])
            return {
                "id": a.ticket,
                "status": "OPEN",
                "created": f"{a.opened:%Y-%m-%dT%H:%M}",
                "account": {
                    "name": a.name,
                    "serial": a.serial,
                    "sku": a.sku,
                    "plan": PLAN_CODES[a.plan],
                },
                "delivery_date": a.delivered.isoformat(),
                "installed": int(a.installed),
                "log": list(a.steps),
            }
        if method == "GET" and len(parts) == 2 and parts[0] == "products":
            p = backend.product(parts[1])
            return {
                "sku": p.sku,
                "name": p.name,
                "family": p.family,
                "year": p.year,
                "power_kw": p.power_kw,
                "weight_kg": p.weight_kg,
                "noise_db": p.noise_db,
                "refrigerant": p.refrigerant,
                "warranty_years": p.warranty_years,
                "ret_days": p.return_days,
                "service_months": p.service_months,
                "firmware": p.firmware,
                "error_codes": [e.code for e in p.errors],
            }
        if method == "GET" and parts == ["slots"]:
            return [
                {
                    "id": s.id,
                    "start": f"{s.start:%Y-%m-%dT%H:%M}",
                    "state": "BOOKED" if s.id in backend.taken else "FREE",
                }
                for s in sorted(backend.slots.values(), key=lambda s: s.start)
            ]
        if method == "POST" and parts == ["rmas"]:
            return {"rma": backend.create_rma(str(body["ticket"]), str(body.get("reason", "")))}
        if method == "POST" and parts == ["visits"]:
            slot = backend.book_visit(str(body["ticket"]), str(body["slot"]))
            return {"visit": slot.id, "status": "CONFIRMED"}
        if method == "POST" and len(parts) == 3 and parts[0] == "tickets":
            if parts[2] == "escalation":
                backend.escalate(parts[1], str(body.get("summary", "")))
                return {"status": "ESCALATED"}
            if parts[2] == "notes":
                backend.add_note(parts[1], str(body.get("text", "")))
                return {"status": "CREATED"}
        raise LookupError

    @function_tool(
        "api",
        RAW_READ_DESCRIPTION if read_only else RAW_DESCRIPTION,
        {
            "method": {"type": "string", "enum": ["GET"] if read_only else ["GET", "POST"]},
            "path": {"type": "string"},
            "body": {"type": "string", "description": "JSON object, or {} for GET"},
        },
    )
    def api(method: str, path: str, body: str) -> Any:
        if read_only and method != "GET":
            raise RuntimeError("HTTP 405")
        try:
            payload = json.loads(body or "{}")
            return route(method, path, payload if isinstance(payload, dict) else {})
        except LookupError:
            raise RuntimeError("HTTP 404") from None
        except BackendError as exc:
            raise RuntimeError("HTTP 409" if "taken" in str(exc) else "HTTP 404") from None
        except (ValueError, KeyError, TypeError):
            raise RuntimeError("HTTP 400") from None

    return api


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
    return f"Now is {NOW:%A, %Y-%m-%d %H:%M}."
