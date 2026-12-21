"""Gemini API (generateContent), straight over HTTP.

Docs: https://ai.google.dev/api/generate-content
Quirks: the model's role is called ``model``, content is ``parts``, tool calls carry no ID and
are matched by function name. ``promptTokenCount`` includes cached tokens, thinking tokens are
reported separately in ``thoughtsTokenCount``.

Two quirks matter for tools:

- ``parameters`` accepts only an OpenAPI subset of JSON Schema. Fields such as
  ``additionalProperties`` are rejected with HTTP 400, so ``gemini_schema`` keeps only the
  supported ones. Docs: https://ai.google.dev/api/caching#Schema
- Gemini 3 models attach a ``thoughtSignature`` to the first ``functionCall`` of a step. It must
  be sent back unchanged, otherwise the next request fails with HTTP 400.
  Docs: https://ai.google.dev/gemini-api/docs/generate-content/thought-signatures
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

# Fields of Gemini's Schema object (OpenAPI 3.0 subset). Everything else is dropped.
SCHEMA_FIELDS = frozenset(
    {
        "type", "format", "title", "description", "nullable", "enum", "default", "example",
        "items", "minItems", "maxItems", "properties", "required", "minProperties",
        "maxProperties", "propertyOrdering", "minLength", "maxLength", "pattern", "minimum",
        "maximum", "anyOf",
    }
)  # fmt: skip


def gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Translate a JSON schema into the subset Gemini's ``parameters`` accepts.

    Drops unsupported fields (``additionalProperties``, ``$schema``, ``const`` becomes ``enum``)
    and turns ``"type": ["string", "null"]`` into ``"type": "string", "nullable": true``.
    """
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key == "const":
            out["enum"] = [value]
        elif key == "type" and isinstance(value, list):
            types = [t for t in value if t != "null"]
            out["type"] = types[0] if len(types) == 1 else types
            if "null" in value:
                out["nullable"] = True
        elif key == "properties":
            out[key] = {name: gemini_schema(sub) for name, sub in value.items()}
        elif key == "items":
            out[key] = gemini_schema(value)
        elif key == "anyOf":
            out[key] = [gemini_schema(sub) for sub in value]
        elif key in SCHEMA_FIELDS:
            out[key] = value
    return out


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
        case ToolCall(name=n, arguments=a, signature=sig):
            part: dict[str, Any] = {"functionCall": {"name": n, "args": a}}
            if sig is not None:
                part["thoughtSignature"] = sig
            return part
        case ToolResult(name=n, content=c, is_error=e):
            key = "error" if e else "result"
            return {"functionResponse": {"name": n, "response": {key: c}}}
        case Thinking(raw=raw) if raw is not None:
            return raw
        case Thinking(text=t):
            return {"text": t, "thought": True}
    raise TypeError(f"Unknown block: {block!r}")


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
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": gemini_schema(t.input_schema),
                        }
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
                sig = part.get("thoughtSignature")
                blocks.append(ToolCall(call_id, fc["name"], fc.get("args", {}), signature=sig))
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
            model=self.model,  # modelVersion is often a snapshot name without a price
            content=tuple(blocks),
            stop_reason=stop,
            usage=usage,
            latency_s=latency_s,
            raw=data,
        )
