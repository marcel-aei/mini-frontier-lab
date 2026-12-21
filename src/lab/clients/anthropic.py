"""Anthropic Messages API, straight over HTTP.

Docs: https://platform.claude.com/docs/en/api/messages
Quirks: ``system`` sits outside the messages, tool results are blocks inside a ``user`` message,
and thinking blocks must be sent back unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lab.clients.base import (
    Block,
    HttpClient,
    HttpRequest,
    Response,
    StopReason,
    Text,
    Thinking,
    Tool,
    ToolCall,
    ToolResult,
    Usage,
)

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"

_STOP: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "stop_sequence": "end_turn",
}


def _block_to_json(block: Block) -> dict[str, Any]:
    match block:
        case Text(text=t):
            return {"type": "text", "text": t}
        case ToolCall(id=i, name=n, arguments=a):
            return {"type": "tool_use", "id": i, "name": n, "input": a}
        case ToolResult(call_id=i, content=c, is_error=e):
            out: dict[str, Any] = {"type": "tool_result", "tool_use_id": i, "content": c}
            if e:
                out["is_error"] = True
            return out
        case Thinking(raw=raw) if raw is not None:
            return raw
        case Thinking(text=t):
            return {"type": "thinking", "thinking": t}
    raise TypeError(f"Unknown block: {block!r}")


class AnthropicClient(HttpClient):
    provider = "anthropic"

    def __init__(
        self,
        model: str,
        transport,
        api_key: str = "",
        effort: str | None = None,
        cache_system: bool = False,
    ):
        super().__init__(model, transport, api_key)
        self.effort = effort
        self.cache_system = cache_system

    def build_request(self, messages, *, system, tools: Sequence[Tool], max_tokens) -> HttpRequest:
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": m.role, "content": [_block_to_json(b) for b in m.content]}
                for m in messages
            ],
        }
        if system and self.cache_system:
            # Cache breakpoint at the end of the system prompt: everything before it is cached.
            body["system"] = [
                {"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}
            ]
        elif system:
            body["system"] = system
        if tools:
            body["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                for t in tools
            ]
        if self.effort:
            body["output_config"] = {"effort": self.effort}
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": API_VERSION,
            "content-type": "application/json",
        }
        return HttpRequest(API_URL, headers, body)

    def parse_response(self, data: dict[str, Any], latency_s: float = 0.0) -> Response:
        blocks: list[Block] = []
        for b in data.get("content", []):
            match b.get("type"):
                case "text":
                    blocks.append(Text(b["text"]))
                case "tool_use":
                    blocks.append(ToolCall(b["id"], b["name"], b.get("input", {})))
                case "thinking" | "redacted_thinking":
                    blocks.append(Thinking(b.get("thinking", ""), raw=b))
        u = data.get("usage", {})
        usage = Usage(
            input_tokens=u.get("input_tokens", 0),
            output_tokens=u.get("output_tokens", 0),
            cache_read_tokens=u.get("cache_read_input_tokens", 0) or 0,
            cache_write_tokens=u.get("cache_creation_input_tokens", 0) or 0,
            reasoning_tokens=(u.get("output_tokens_details") or {}).get("thinking_tokens", 0),
        )
        return Response(
            provider=self.provider,
            model=self.model,
            content=tuple(blocks),
            stop_reason=_STOP.get(data.get("stop_reason") or "", "other"),
            usage=usage,
            latency_s=latency_s,
            raw=data,
        )
