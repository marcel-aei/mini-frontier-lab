"""Anthropic Messages API, straight over HTTP.

Docs: https://platform.claude.com/docs/en/api/messages
Quirks: ``system`` sits outside the messages, tool results are blocks inside a ``user`` message,
and thinking blocks must be sent back unchanged.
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

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"

_STOP: dict[str, StopReason] = {
    "end_turn": "end_turn",
    "tool_use": "tool_use",
    "max_tokens": "max_tokens",
    "refusal": "refusal",
    "stop_sequence": "end_turn",
}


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
        raise NotImplementedError("Anthropic Messages API: build the request body")

    def parse_response(self, data: dict[str, Any], latency_s: float = 0.0) -> Response:
        raise NotImplementedError("Anthropic Messages API: parse the response")
