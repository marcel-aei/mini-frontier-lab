"""Local models via the OpenAI-compatible Chat Completions API (vLLM, Ollama, llama.cpp).

Chat Completions is the older OpenAI format that almost every inference server speaks.
From chapter 13 on, our own model plugs in here.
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

_STOP: dict[str, StopReason] = {
    "stop": "end_turn",
    "tool_calls": "tool_use",
    "length": "max_tokens",
}


class LocalClient(HttpClient):
    provider = "local"

    def __init__(self, model: str, transport, base_url: str = "http://localhost:8000/v1"):
        super().__init__(model, transport, api_key="local")
        self.base_url = base_url.rstrip("/")

    def build_request(self, messages, *, system, tools: Sequence[Tool], max_tokens) -> HttpRequest:
        raise NotImplementedError("Chat Completions: build the request body")

    def parse_response(self, data: dict[str, Any], latency_s: float = 0.0) -> Response:
        raise NotImplementedError("Chat Completions: parse the response")
