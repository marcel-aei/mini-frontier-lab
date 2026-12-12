"""Tools over the support backend, in two designs, and the skills that explain the workflows.

``support_tools`` are designed for the model: one tool per thing the support team does, results
that state what the workflow needs (days since delivery, hours a ticket is open), errors that say
what to do next, and a guard against a second RMA for the same ticket.

``raw_api_tool`` is the other common design: the existing REST API wrapped as one tool. It is
complete, but the model gets dates instead of durations, plan codes instead of names, all slots
instead of the free ones, and bare status codes as errors. Lesson 04.2 measures the difference on
the same tasks.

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


def now_line() -> str:
    raise NotImplementedError
