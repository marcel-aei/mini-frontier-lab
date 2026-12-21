"""OpenAI Responses API, straight over HTTP.

Docs: https://developers.openai.com/api/reference/resources/responses
Quirks: messages and tool calls are peer *items* in ``input``/``output``. A tool result is its
own item ``function_call_output``, and arguments arrive as a JSON *string*.
``usage.input_tokens`` includes cached tokens, so we subtract them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from lab.clients.base import (
    HttpClient,
    HttpRequest,
    Response,
    Tool,
)

API_URL = "https://api.openai.com/v1/responses"


class OpenAIClient(HttpClient):
    provider = "openai"
    api_url = API_URL

    def __init__(self, model: str, transport, api_key: str = "", effort: str | None = None):
        super().__init__(model, transport, api_key)
        self.effort = effort

    def build_request(self, messages, *, system, tools: Sequence[Tool], max_tokens) -> HttpRequest:
        raise NotImplementedError("OpenAI Responses API: build the request body")

    def parse_response(self, data: dict[str, Any], latency_s: float = 0.0) -> Response:
        raise NotImplementedError("OpenAI Responses API: parse the response")
