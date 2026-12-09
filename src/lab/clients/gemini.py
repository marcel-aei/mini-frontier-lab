"""Gemini API (generateContent), direkt über HTTP.

Doku: https://ai.google.dev/api/generate-content
Eigenheiten: die Rolle des Modells heißt ``model``, Inhalte sind ``parts``, Tool-Aufrufe haben
keine ID und werden über den Funktionsnamen zugeordnet. ``promptTokenCount`` enthält gecachte
Tokens, Thinking-Tokens stehen separat in ``thoughtsTokenCount``.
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

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

_STOP: dict[str, StopReason] = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "refusal",
    "PROHIBITED_CONTENT": "refusal",
}


def _part(block: Block) -> dict[str, Any]:
    match block:
        case Text(text=t):
            return {"text": t}
        case ToolCall(name=n, arguments=a):
            return {"functionCall": {"name": n, "args": a}}
        case ToolResult(name=n, content=c, is_error=e):
            key = "error" if e else "result"
            return {"functionResponse": {"name": n, "response": {key: c}}}
        case Thinking(raw=raw) if raw is not None:
            return raw
        case Thinking(text=t):
            return {"text": t, "thought": True}
    raise TypeError(f"Unbekannter Block: {block!r}")


class GeminiClient(HttpClient):
    provider = "gemini"

    def __init__(
        self, model: str, transport, api_key: str = "", thinking_budget: int | None = None
    ):
        super().__init__(model, transport, api_key)
        self.thinking_budget = thinking_budget

    def build_request(self, messages, *, system, tools: Sequence[Tool], max_tokens) -> HttpRequest:
        body: dict[str, Any] = {
            "contents": [
                {
                    "role": "model" if m.role == "assistant" else "user",
                    "parts": [_part(b) for b in m.content],
                }
                for m in messages
            ],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        if tools:
            body["tools"] = [
                {
                    "functionDeclarations": [
                        {"name": t.name, "description": t.description, "parameters": t.input_schema}
                        for t in tools
                    ]
                }
            ]
        if self.thinking_budget is not None:
            body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": self.thinking_budget}
        url = f"{API_BASE}/{self.model}:generateContent"
        headers = {"x-goog-api-key": self.api_key, "content-type": "application/json"}
        return HttpRequest(url, headers, body)

    def parse_response(self, data: dict[str, Any], latency_s: float = 0.0) -> Response:
        blocks: list[Block] = []
        candidates = data.get("candidates") or [{}]
        cand = candidates[0]
        for i, part in enumerate((cand.get("content") or {}).get("parts", [])):
            if "functionCall" in part:
                fc = part["functionCall"]
                call_id = fc.get("id") or f"{fc['name']}-{i}"
                blocks.append(ToolCall(call_id, fc["name"], fc.get("args", {})))
            elif part.get("thought"):
                blocks.append(Thinking(part.get("text", ""), raw=part))
            elif "text" in part:
                blocks.append(Text(part["text"]))
        u = data.get("usageMetadata", {})
        cached = u.get("cachedContentTokenCount", 0)
        thoughts = u.get("thoughtsTokenCount", 0)
        usage = Usage(
            input_tokens=u.get("promptTokenCount", 0) - cached,
            output_tokens=u.get("candidatesTokenCount", 0) + thoughts,
            cache_read_tokens=cached,
            reasoning_tokens=thoughts,
        )
        stop: StopReason = (
            "tool_use"
            if any(isinstance(b, ToolCall) for b in blocks)
            else _STOP.get(cand.get("finishReason", ""), "other")
        )
        return Response(
            provider=self.provider,
            model=self.model,  # modelVersion ist oft ein Snapshot-Name ohne Preis
            content=tuple(blocks),
            stop_reason=stop,
            usage=usage,
            latency_s=latency_s,
            raw=data,
        )
