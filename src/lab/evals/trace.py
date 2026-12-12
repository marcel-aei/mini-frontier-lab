"""Traces and failure modes: what an agent did, step by step, and how it went wrong.

An eval that reports only a success rate says that something fails, not what. Error analysis
starts from the traces: every model call and every tool call of a run, with its arguments, its
result, its tokens and its time. ``spans`` turns a run into such a trace, one span per model call
and one per tool call, with the attribute names of the OpenTelemetry conventions for generative
AI (``gen_ai.*``), so the same records can go to any tracing backend.

``failure_mode`` is the first, mechanical step of error analysis: it compares the writes of a
run with the expected ones and names the kind of deviation. The second step, reading the traces
of each kind and writing down why, stays with a person; lesson 05.1 does it for the failures of
chapter 04.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from lab.clients.base import Message, Response, ToolResult

WRITE_TOOLS = {"create_rma": "rma", "book_visit": "visit", "escalate_ticket": "escalation"}
# The workflow a request names, and the writes it may lead to.
ALLOWED = {"rma": {"rma"}, "visit": {"visit", "escalation"}, "escalation": {"escalation"}}
MODES = (
    "ok",
    "no action",
    "wrong decision",
    "wrong slot",
    "unrequested action",
    "extra write",
    "duplicate",
    "out of scope",
    "missing email",
)


@dataclass
class Span:
    name: str
    start: float
    end: float
    attributes: dict[str, Any] = field(default_factory=dict)
    parent: str = "run"

    def as_dict(self) -> dict[str, Any]:
        raise NotImplementedError


def tool_results(messages: Sequence[Message]) -> list[ToolResult]:
    raise NotImplementedError


def spans(responses: Sequence[Response], messages: Sequence[Message]) -> list[Span]:
    """One span per model call (``chat``) and per tool call (``execute_tool``), on one clock
    that adds up the latencies of the model calls; tool calls take no time in the sandbox."""
    raise NotImplementedError


def to_jsonl(items: Iterable[Span]) -> str:
    raise NotImplementedError


def writes_of(tool_trace: Iterable[tuple[str, dict]]) -> list[tuple[str, str, str]]:
    """The write attempts in a trace as (kind, ticket, slot), whether the backend took them or
    not. For the REST API of chapter 04, the method and path decide; a call without a ticket
    cannot have written anything and is left out."""
    raise NotImplementedError


def failure_mode(
    kind: str,
    expected: Sequence[tuple[str, str, str]],
    got: Sequence[tuple[str, str, str]],
    tickets: Sequence[str] = (),
) -> str:
    """Name the deviation of the consequential writes ``got`` from ``expected`` for one ticket
    whose request named the workflow ``kind``. ``tickets`` are the tickets the request named;
    a write on any other ticket is out of scope."""
    raise NotImplementedError


def tally(modes: Iterable[str]) -> dict[str, int]:
    raise NotImplementedError
