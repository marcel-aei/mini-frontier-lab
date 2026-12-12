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
    HttpClient,
    HttpRequest,
    Response,
    StopReason,
    Tool,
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
    raise NotImplementedError("Gemini: keep only the Schema fields the API accepts")


_STOP: dict[str, StopReason] = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "refusal",
    "PROHIBITED_CONTENT": "refusal",
}


class GeminiClient(HttpClient):
    provider = "gemini"

    def __init__(
        self, model: str, transport, api_key: str = "", thinking_budget: int | None = None
    ):
        super().__init__(model, transport, api_key)
        self.thinking_budget = thinking_budget

    def build_request(self, messages, *, system, tools: Sequence[Tool], max_tokens) -> HttpRequest:
        raise NotImplementedError("Gemini generateContent: build the request body")

    def parse_response(self, data: dict[str, Any], latency_s: float = 0.0) -> Response:
        raise NotImplementedError("Gemini generateContent: parse the response")
