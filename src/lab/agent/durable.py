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
    raise NotImplementedError


@dataclass
class OracleClient:
    """A perfect agent for ``task``: looks up the ticket, makes the expected writes one per step,
    then answers. Call ids depend only on the step, as a recorded model's would on replay."""

    task: Task
    calls: int = 0
    model: str = "oracle"
    provider: str = "oracle"

    def plan(self) -> list[ToolCall]:
        raise NotImplementedError

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[Tool] = (),
        max_tokens: int = 1024,
    ) -> Response:
        raise NotImplementedError


# --- the journal ----------------------------------------------------------------------------------


def _encode(block) -> dict[str, Any]:
    raise NotImplementedError


def _decode(data: dict[str, Any]):
    raise NotImplementedError


@dataclass
class Journal:
    """Append-only log of the run: one JSON line per model response and per tool result.
    ``lines`` stands for a file that survives the process (or a row in a database)."""

    lines: list[str] = field(default_factory=list)

    def append(self, role: str, blocks) -> None:
        raise NotImplementedError

    def messages(self) -> list[Message]:
        raise NotImplementedError


@dataclass
class DurableRun:
    verdict: Verdict
    model_calls: int
    crashed: bool
    duplicates: int  # writes of any kind, notes included, made more than once

    @property
    def clean(self) -> bool:
        raise NotImplementedError


def _loop(client, task, tools, journal, crash: CrashAt | None, max_steps: int = 8) -> None:
    raise NotImplementedError


def run_durable(task: Task, customer, strategy: str, crash: CrashAt | None) -> DurableRun:
    """Run ``task`` with the oracle, crash once at ``crash``, continue with ``strategy``."""
    raise NotImplementedError


def crash_points(task: Task) -> list[CrashAt]:
    """A crash at every phase of every step that writes (every step after the lookup)."""
    raise NotImplementedError


@dataclass
class Tally:
    clean: int = 0
    runs: int = 0
    duplicates: int = 0
    model_calls: int = 0


def crash_experiment(customers, crash: bool = True) -> dict[tuple[str, str], Tally]:
    """Every strategy against a crash at every phase of every write, for every task of every
    customer. With ``crash=False`` the same runs without a crash: the control."""
    raise NotImplementedError
