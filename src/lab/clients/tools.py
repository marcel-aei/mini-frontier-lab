"""The tool loop without an SDK.

The model decides *which* tool to call with *which* arguments. Our code does the executing.
The loop is always the same:

1. Send the request with the tool schemas.
2. If the response contains tool calls, execute all of them and return *all* results in *one*
   ``user`` message. Errors are reported as ``is_error``, never swallowed.
3. Repeat until the model answers without a tool call or the step limit kicks in.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from lab.clients.base import LLMClient, Message, Response, Tool, ToolResult, Usage
from lab.core.cost import cost_usd


@dataclass(frozen=True)
class FunctionTool:
    """A tool: schema for the model plus a Python function for us."""

    tool: Tool
    fn: Callable[..., Any]

    @property
    def name(self) -> str:
        return self.tool.name


def function_tool(name: str, description: str, properties: dict[str, Any], required=None):
    """Decorator: turns a Python function into a FunctionTool with a strict JSON schema."""
    schema = {
        "type": "object",
        "properties": properties,
        "required": list(required if required is not None else properties),
        "additionalProperties": False,
    }

    def wrap(fn: Callable[..., Any]) -> FunctionTool:
        return FunctionTool(Tool(name, description, schema), fn)

    return wrap


@dataclass
class LoopResult:
    messages: list[Message]
    responses: list[Response] = field(default_factory=list)
    stopped_by: str = "end_turn"

    @property
    def final_text(self) -> str:
        return self.responses[-1].text if self.responses else ""

    @property
    def usage(self) -> Usage:
        total = Usage()
        for r in self.responses:
            total = total + r.usage
        return total

    @property
    def cost_usd(self) -> float:
        return sum(cost_usd(r.usage, r.model) for r in self.responses)

    @property
    def tool_trace(self) -> list[tuple[str, dict[str, Any]]]:
        return [(c.name, c.arguments) for r in self.responses for c in r.tool_calls]


def execute(call, tools: dict[str, FunctionTool]) -> ToolResult:
    """Execute one call. Unknown tools and exceptions become error results."""
    if call.name not in tools:
        return ToolResult(call.id, f"Unknown tool {call.name!r}", call.name, is_error=True)
    try:
        value = tools[call.name].fn(**call.arguments)
    except Exception as exc:  # noqa: BLE001 - the model should see the error and react
        return ToolResult(call.id, f"{type(exc).__name__}: {exc}", call.name, is_error=True)
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return ToolResult(call.id, content, call.name)


def run_tool_loop(
    client: LLMClient,
    messages: Sequence[Message],
    tools: Sequence[FunctionTool],
    *,
    system: str | None = None,
    max_steps: int = 8,
    max_tokens: int = 1024,
) -> LoopResult:
    registry = {t.name: t for t in tools}
    schemas = [t.tool for t in tools]
    result = LoopResult(messages=list(messages))
    for _ in range(max_steps):
        resp = client.complete(result.messages, system=system, tools=schemas, max_tokens=max_tokens)
        result.responses.append(resp)
        result.messages.append(resp.as_message())
        if resp.stop_reason != "tool_use":
            result.stopped_by = resp.stop_reason
            return result
        outputs = tuple(execute(c, registry) for c in resp.tool_calls)
        result.messages.append(Message("user", outputs))
    result.stopped_by = "max_steps"
    return result
