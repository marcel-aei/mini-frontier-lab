"""OpenAI Responses API, direkt über HTTP.

Doku: https://developers.openai.com/api/reference/responses
Eigenheiten: Nachrichten und Tool-Aufrufe sind gleichrangige *Items* in ``input``/``output``.
Ein Tool-Ergebnis ist ein eigenes Item ``function_call_output``, die Argumente kommen als
JSON-*String*. ``usage.input_tokens`` enthält gecachte Tokens, wir rechnen sie heraus.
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
                    out = f"FEHLER: {c}" if e else c
                    items.append({"type": "function_call_output", "call_id": i, "output": out})
                case Thinking():
                    # Reasoning-Items lassen wir weg: mit store=False bräuchte das Zurückschicken
                    # include=["reasoning.encrypted_content"]. Für Kapitel 01 reicht das.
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
                    args = json.loads(item.get("arguments") or "{}")
                    blocks.append(ToolCall(item["call_id"], item["name"], args))
                case "reasoning":
                    summary = " ".join(s.get("text", "") for s in item.get("summary", []))
                    blocks.append(Thinking(summary, raw=item))
        u = data.get("usage", {})
        cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
        reasoning = (u.get("output_tokens_details") or {}).get("reasoning_tokens", 0)
        usage = Usage(
            input_tokens=u.get("input_tokens", 0) - cached,
            output_tokens=u.get("output_tokens", 0),
            cache_read_tokens=cached,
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
