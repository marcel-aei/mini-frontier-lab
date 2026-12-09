"""Lokale Modelle über die OpenAI-kompatible Chat-Completions-API (vLLM, Ollama, llama.cpp).

Chat Completions ist das ältere OpenAI-Format, das fast jeder Inference-Server spricht.
Ab Kapitel 13 hängt hier das eigene Modell dran.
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
    Tool,
    ToolCall,
    ToolResult,
    Usage,
)

_STOP: dict[str, StopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
}


def chat_messages(messages, system: str | None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
    for m in messages:
        text = "".join(b.text for b in m.content if isinstance(b, Text))
        calls = [b for b in m.content if isinstance(b, ToolCall)]
        results = [b for b in m.content if isinstance(b, ToolResult)]
        for r in results:
            out.append({"role": "tool", "tool_call_id": r.call_id, "content": r.content})
        if m.role == "assistant":
            msg: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = [
                    {
                        "id": c.id,
                        "type": "function",
                        "function": {"name": c.name, "arguments": json.dumps(c.arguments)},
                    }
                    for c in calls
                ]
            out.append(msg)
        elif text:
            out.append({"role": "user", "content": text})
    return out


class LocalClient(HttpClient):
    provider = "local"

    def __init__(self, model: str, transport, base_url: str = "http://localhost:8000/v1"):
        super().__init__(model, transport, api_key="local")
        self.base_url = base_url.rstrip("/")

    def build_request(self, messages, *, system, tools: Sequence[Tool], max_tokens) -> HttpRequest:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": chat_messages(messages, system),
            "max_tokens": max_tokens,
        }
        if tools:
            body["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.input_schema,
                    },
                }
                for t in tools
            ]
        return HttpRequest(f"{self.base_url}/chat/completions", {}, body)

    def parse_response(self, data: dict[str, Any], latency_s: float = 0.0) -> Response:
        choice = data["choices"][0]
        msg = choice["message"]
        blocks: list[Block] = []
        if msg.get("content"):
            blocks.append(Text(msg["content"]))
        for c in msg.get("tool_calls") or []:
            fn = c["function"]
            blocks.append(ToolCall(c["id"], fn["name"], json.loads(fn.get("arguments") or "{}")))
        u = data.get("usage", {})
        usage = Usage(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
        return Response(
            provider=self.provider,
            model="local",
            content=tuple(blocks),
            stop_reason=_STOP.get(choice.get("finish_reason", ""), "other"),
            usage=usage,
            latency_s=latency_s,
            raw=data,
        )
