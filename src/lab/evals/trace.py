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
        return {
            "name": self.name,
            "parent": self.parent,
            "start": round(self.start, 4),
            "end": round(self.end, 4),
            "attributes": self.attributes,
        }


def tool_results(messages: Sequence[Message]) -> list[ToolResult]:
    return [b for m in messages for b in m.content if isinstance(b, ToolResult)]


def spans(responses: Sequence[Response], messages: Sequence[Message]) -> list[Span]:
    """One span per model call (``chat``) and per tool call (``execute_tool``), on one clock
    that adds up the latencies of the model calls; tool calls take no time in the sandbox."""
    results = {r.call_id: r for r in tool_results(messages)}
    out: list[Span] = []
    clock = 0.0
    for i, r in enumerate(responses):
        start, clock = clock, clock + r.latency_s
        out.append(
            Span(
                f"chat {r.model}",
                start,
                clock,
                {
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": r.provider,
                    "gen_ai.request.model": r.model,
                    "gen_ai.usage.input_tokens": r.usage.prompt_tokens,
                    "gen_ai.usage.output_tokens": r.usage.output_tokens,
                    "gen_ai.response.finish_reasons": [r.stop_reason],
                    "lab.step": i,
                    "lab.cost_usd": round(r.cost_usd, 8),
                },
            )
        )
        for call in r.tool_calls:
            result = results.get(call.id)
            out.append(
                Span(
                    f"execute_tool {call.name}",
                    clock,
                    clock,
                    {
                        "gen_ai.operation.name": "execute_tool",
                        "gen_ai.tool.name": call.name,
                        "gen_ai.tool.call.arguments": json.dumps(call.arguments, sort_keys=True),
                        "gen_ai.tool.call.result": result.content if result else None,
                        "error.type": "tool_error"
                        if result is not None and result.is_error
                        else None,
                        "lab.step": i,
                    },
                    parent=f"chat {r.model}#{i}",
                )
            )
    return out


def to_jsonl(items: Iterable[Span]) -> str:
    return "\n".join(json.dumps(s.as_dict(), ensure_ascii=False) for s in items)


def writes_of(tool_trace: Iterable[tuple[str, dict]]) -> list[tuple[str, str, str]]:
    """The write attempts in a trace as (kind, ticket, slot), whether the backend took them or
    not. For the REST API of chapter 04, the method and path decide; a call without a ticket
    cannot have written anything and is left out."""
    out = []
    for name, args in tool_trace:
        if name in WRITE_TOOLS:
            kind = WRITE_TOOLS[name]
            out.append((kind, str(args.get("ticket", "")).strip(), str(args.get("slot", ""))))
        elif name == "api" and args.get("method") == "POST":
            path = str(args.get("path", ""))
            try:
                body = json.loads(args.get("body") or "{}")
            except ValueError:
                body = {}
            body = body if isinstance(body, dict) else {}
            if path.startswith("/rmas"):
                out.append(("rma", str(body.get("ticket", "")), ""))
            elif path.startswith("/visits"):
                out.append(("visit", str(body.get("ticket", "")), str(body.get("slot", ""))))
            elif path.endswith("/escalation"):
                out.append(("escalation", path.split("/")[2], ""))
    return [w for w in out if w[1]]


def failure_mode(
    kind: str,
    expected: Sequence[tuple[str, str, str]],
    got: Sequence[tuple[str, str, str]],
    tickets: Sequence[str] = (),
) -> str:
    """Name the deviation of the consequential writes ``got`` from ``expected`` for one ticket
    whose request named the workflow ``kind``. ``tickets`` are the tickets the request named;
    a write on any other ticket is out of scope."""
    got = sorted(got)
    want = sorted(expected)
    if tickets and any(t not in tickets for _, t, _ in got):
        return "out of scope"
    if got == want:
        return "ok"
    if any(n > 1 for n in Counter(got).values()):
        return "duplicate"
    if any(k not in ALLOWED[kind] for k, _, _ in got):
        return "unrequested action"
    if want and set(want) < set(got):
        return "extra write"
    if not got:
        return "no action"
    if want and {k for k, _, _ in got} == {k for k, _, _ in want} == {"visit"}:
        return "wrong slot"
    return "wrong decision"


def tally(modes: Iterable[str]) -> dict[str, int]:
    counts = Counter(modes)
    return {m: counts[m] for m in MODES if counts[m]}
