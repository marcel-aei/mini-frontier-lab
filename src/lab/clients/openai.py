"""OpenAI Responses API, straight over HTTP.

Docs: https://developers.openai.com/api/reference/resources/responses
Quirks: messages and tool calls are peer *items* in ``input``/``output``. A tool result is its
own item ``function_call_output``, and arguments arrive as a JSON *string*.
``usage.input_tokens`` includes cached tokens and tokens written to the cache, so we subtract
both. Newer models report writes as ``input_tokens_details.cache_write_tokens`` and bill them at
1.25 times the input price: https://developers.openai.com/api/docs/guides/prompt-caching
"""

from __future__ import annotations

import json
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

API_URL = "https://api.openai.com/v1/responses"


def _items(messages) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for m in messages:
        texts: list[str] = []
        for b in m.content:
            match b:
                case Text(text=t):
                    texts.append(t)
                case ToolCall(id=i, name=n, arguments=a):
                    items.append(
                        {
                            "type": "function_call",
                            "call_id": i,
                            "name": n,
                            "arguments": json.dumps(a, ensure_ascii=False),
                        }
                    )
                case ToolResult(call_id=i, content=c, is_error=e):
                    out = f"ERROR: {c}" if e else c
                    items.append({"type": "function_call_output", "call_id": i, "output": out})
                case Thinking():
                    # We drop reasoning items: with store=False, sending them back would need
                    # include=["reasoning.encrypted_content"]. Good enough for chapter 01.
                    pass
        if texts:
            items.append({"role": m.role, "content": "".join(texts)})
    return items


class OpenAIClient(HttpClient):
    provider = "openai"
    api_url = API_URL

    def __init__(self, model: str, transport, api_key: str = "", effort: str | None = None):
        super().__init__(model, transport, api_key)
        self.effort = effort

    def build_request(self, messages, *, system, tools: Sequence[Tool], max_tokens) -> HttpRequest:
        body: dict[str, Any] = {
            "model": self.model,
            "input": _items(messages),
            "max_output_tokens": max_tokens,
            "store": False,
        }
        if system:
            body["instructions"] = system
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.input_schema,
                }
                for t in tools
            ]
        if self.effort:
            body["reasoning"] = {"effort": self.effort}
        headers = {"authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        return HttpRequest(self.api_url, headers, body)

    def parse_response(self, data: dict[str, Any], latency_s: float = 0.0) -> Response:
        blocks: list[Block] = []
        for item in data.get("output", []):
            match item.get("type"):
                case "message":
                    for c in item.get("content", []):
                        if c.get("type") == "output_text":
                            blocks.append(Text(c["text"]))
                case "function_call":
                    args = _arguments(item.get("arguments") or "{}")
                    blocks.append(ToolCall(item["call_id"], item["name"], args))
                case "reasoning":
                    summary = " ".join(s.get("text", "") for s in item.get("summary", []))
                    blocks.append(Thinking(summary, raw=item))
        u = data.get("usage", {})
        details = u.get("input_tokens_details") or {}
        cached = details.get("cached_tokens", 0) or 0
        written = details.get("cache_write_tokens", 0) or 0
        reasoning = (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        usage = Usage(
            input_tokens=u.get("input_tokens", 0) - cached - written,
            output_tokens=u.get("output_tokens", 0),
            cache_read_tokens=cached,
            cache_write_tokens=written,
            reasoning_tokens=reasoning,
        )
        stop: StopReason
        if any(isinstance(b, ToolCall) for b in blocks):
            stop = "tool_use"
        elif data.get("status") == "incomplete":
            reason = (data.get("incomplete_details") or {}).get("reason")
            stop = "max_tokens" if reason == "max_output_tokens" else "other"
        else:
            stop = "end_turn"
        return Response(
            provider=self.provider,
            model=self.model,
            content=tuple(blocks),
            stop_reason=stop,
            usage=usage,
            latency_s=latency_s,
            raw=data,
        )


def _arguments(raw: str) -> dict[str, Any]:
    """The arguments of a function call. A call cut off at ``max_output_tokens`` carries JSON that
    ends in the middle; it is kept as one string, so the tool fails with an error the model sees
    instead of the client raising."""
    try:
        args = json.loads(raw)
    except json.JSONDecodeError:
        return {"unparsed_arguments": raw}
    return args if isinstance(args, dict) else {"unparsed_arguments": raw}
