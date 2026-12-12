"""Durable state: an agent that crashes in the middle of a task and continues.

An agent run takes seconds to hours, and the process that runs it can die at any point: a deploy,
an out-of-memory kill, a lost connection. The writes it made before stay made. Three ways to
continue:

* ``restart``: run the task again from the beginning. Every model call is paid again, and every
  write made before the crash is made again.
* ``resume``: the loop appends every model response and every tool result to a journal (one JSON
  line each) before it moves on. After the crash it replays the journal without calling the model
  and continues where it stopped. Only the step in flight is repeated: a tool call that was
  executed but whose result was not yet written down runs twice.
* ``resume`` with idempotency keys: every write carries a key made of the run and the call id.
  The backend answers a repeated key with the first result and changes nothing, so the repeated
  step is harmless.

``OracleClient`` plays a perfect agent, so that every failure here is caused by the crash and not
by the model. Lesson 04.4 injects a crash at every write of every task and counts the damage.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from lab.agent.backend import Backend, BackendError
from lab.agent.tasks import Task, Verdict, verify
from lab.clients.base import Message, Response, Text, Tool, ToolCall, ToolResult, Usage
from lab.clients.tools import FunctionTool, execute, function_tool

PHASES = ("before_tool", "after_tool", "after_log")
STRATEGIES = ("restart", "resume", "resume+keys")


class Crash(Exception):
    """The process died."""


@dataclass(frozen=True)
class CrashAt:
    step: int  # the model step whose tool call crashes (0 = first response)
    phase: str  # before_tool | after_tool | after_log


def write_tools(backend: Backend, run_id: str | None) -> list[FunctionTool]:
    """The backend's writes as tools, without business guards. With ``run_id`` every write
    carries the idempotency key ``<run_id>:<call id>``; the loop passes the call id."""

    def key(call_id: str) -> str | None:
        return f"{run_id}:{call_id}" if run_id else None

    @function_tool("get_ticket", "Look up a ticket.", {"ticket": {"type": "string"}})
    def get_ticket(ticket: str, _call: str = "") -> dict[str, Any]:
        a = backend.account(ticket)
        return {"ticket": a.ticket, "plan": a.plan, "installed": a.installed}

    @function_tool("create_rma", "Issue an RMA.", {"ticket": {"type": "string"}})
    def create_rma(ticket: str, _call: str = "") -> str:
        return backend.create_rma(ticket, "customer return", key=key(_call))

    @function_tool(
        "book_visit", "Book a slot.", {"ticket": {"type": "string"}, "slot": {"type": "string"}}
    )
    def book_visit(ticket: str, slot: str, _call: str = "") -> str:
        try:
            return backend.book_visit(ticket, slot, key=key(_call)).id
        except BackendError as exc:
            raise ValueError(str(exc)) from exc

    @function_tool("escalate_ticket", "Escalate a ticket.", {"ticket": {"type": "string"}})
    def escalate_ticket(ticket: str, _call: str = "") -> str:
        return backend.escalate(ticket, "no solution within the limit", key=key(_call))

    @function_tool(
        "add_note", "Add a note.", {"ticket": {"type": "string"}, "text": {"type": "string"}}
    )
    def add_note(ticket: str, text: str, _call: str = "") -> str:
        return backend.add_note(ticket, text, key=key(_call))

    return [get_ticket, create_rma, book_visit, escalate_ticket, add_note]


@dataclass
class OracleClient:
    """A perfect agent for ``task``: looks up the ticket, makes the expected writes one per step,
    then answers. Call ids depend only on the step, as a recorded model's would on replay."""

    task: Task
    calls: int = 0
    model: str = "oracle"
    provider: str = "oracle"

    def plan(self) -> list[ToolCall]:
        t = self.task.ticket
        steps = [ToolCall("call-0", "get_ticket", {"ticket": t})]
        for i, (kind, _, value) in enumerate(self.task.expected, 1):
            if kind == "rma":
                steps.append(ToolCall(f"call-{i}", "create_rma", {"ticket": t}))
            elif kind == "visit":
                steps.append(ToolCall(f"call-{i}", "book_visit", {"ticket": t, "slot": value}))
            else:
                steps.append(ToolCall(f"call-{i}", "escalate_ticket", {"ticket": t}))
        if not self.task.expected:
            steps.append(ToolCall("call-1", "add_note", {"ticket": t, "text": "no action"}))
        return steps

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[Tool] = (),
        max_tokens: int = 1024,
    ) -> Response:
        self.calls += 1
        step = sum(1 for m in messages if m.role == "assistant")
        plan = self.plan()
        if step < len(plan):
            return Response("oracle", "oracle", (plan[step],), "tool_use", Usage(1, 1))
        return Response("oracle", "oracle", (Text("Done."),), "end_turn", Usage(1, 1))


# --- the journal ----------------------------------------------------------------------------------


def _encode(block) -> dict[str, Any]:
    if isinstance(block, ToolCall):
        return {"type": "tool_call", "id": block.id, "name": block.name, "args": block.arguments}
    if isinstance(block, ToolResult):
        return {
            "type": "tool_result",
            "id": block.call_id,
            "content": block.content,
            "error": block.is_error,
        }
    return {"type": "text", "text": block.text}


def _decode(data: dict[str, Any]):
    if data["type"] == "tool_call":
        return ToolCall(data["id"], data["name"], data["args"])
    if data["type"] == "tool_result":
        return ToolResult(data["id"], data["content"], is_error=data["error"])
    return Text(data["text"])


@dataclass
class Journal:
    """Append-only log of the run: one JSON line per model response and per tool result.
    ``lines`` stands for a file that survives the process (or a row in a database)."""

    lines: list[str] = field(default_factory=list)

    def append(self, role: str, blocks) -> None:
        self.lines.append(json.dumps({"role": role, "blocks": [_encode(b) for b in blocks]}))

    def messages(self) -> list[Message]:
        out = []
        for line in self.lines:
            data = json.loads(line)
            out.append(Message(data["role"], tuple(_decode(b) for b in data["blocks"])))
        return out


@dataclass
class DurableRun:
    verdict: Verdict
    model_calls: int
    crashed: bool
    duplicates: int  # writes of any kind, notes included, made more than once

    @property
    def clean(self) -> bool:
        return self.verdict.passed and self.duplicates == 0


def _loop(client, task, tools, journal, crash: CrashAt | None, max_steps: int = 8) -> None:
    registry = {t.name: t for t in tools}
    schemas = [t.tool for t in tools]
    messages = [Message.user(task.prompt), *journal.messages()]
    while sum(1 for m in messages if m.role == "assistant") < max_steps:
        if messages[-1].role == "assistant":  # replayed a response whose results were lost
            response_blocks = messages[-1].content
        else:
            response = client.complete(messages, tools=schemas)
            response_blocks = response.content
            journal.append("assistant", response_blocks)
            messages.append(Message("assistant", response_blocks))
        calls = [b for b in response_blocks if isinstance(b, ToolCall)]
        if not calls:
            return
        step = sum(1 for m in messages if m.role == "assistant") - 1
        results = []
        for call in calls:
            hit = crash is not None and crash.step == step
            if hit and crash.phase == "before_tool":
                raise Crash
            args = dict(call.arguments)
            if "_call" in registry[call.name].fn.__code__.co_varnames:
                args["_call"] = call.id
            results.append(execute(ToolCall(call.id, call.name, args), registry))
            if hit and crash.phase == "after_tool":
                raise Crash
        journal.append("user", results)
        messages.append(Message("user", tuple(results)))
        if crash is not None and crash.step == step and crash.phase == "after_log":
            raise Crash


def run_durable(task: Task, customer, strategy: str, crash: CrashAt | None) -> DurableRun:
    """Run ``task`` with the oracle, crash once at ``crash``, continue with ``strategy``."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}, allowed: {STRATEGIES}")
    backend = task.backend(customer)
    client = OracleClient(task)
    run_id = f"run-{task.id}" if strategy == "resume+keys" else None
    tools = write_tools(backend, run_id)
    journal = Journal()
    crashed = False
    try:
        _loop(client, task, tools, journal, crash)
    except Crash:
        crashed = True
        if strategy == "restart":
            journal = Journal()
        _loop(client, task, tools, journal, None)
    kinds = [(w.kind, w.ticket) for w in backend.writes]
    duplicates = len(kinds) - len(set(kinds))
    return DurableRun(verify(task, backend), client.calls, crashed, duplicates)


def crash_points(task: Task) -> list[CrashAt]:
    """A crash at every phase of every step that writes (every step after the lookup)."""
    steps = len(OracleClient(task).plan())
    return [CrashAt(step, phase) for step in range(1, steps) for phase in PHASES]


@dataclass
class Tally:
    clean: int = 0
    runs: int = 0
    duplicates: int = 0
    model_calls: int = 0


def crash_experiment(customers, crash: bool = True) -> dict[tuple[str, str], Tally]:
    """Every strategy against a crash at every phase of every write, for every task of every
    customer. With ``crash=False`` the same runs without a crash: the control."""
    from lab.agent.tasks import make_tasks

    out: dict[tuple[str, str], Tally] = {}
    for customer in customers:
        for task in make_tasks(customer):
            points = crash_points(task) if crash else [None]
            for point in points:
                for strategy in STRATEGIES:
                    run = run_durable(task, customer, strategy, point)
                    tally = out.setdefault((strategy, point.phase if point else "none"), Tally())
                    tally.runs += 1
                    tally.clean += run.clean
                    tally.duplicates += run.duplicates
                    tally.model_calls += run.model_calls
    return out
