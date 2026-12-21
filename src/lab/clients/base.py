"""A shared vocabulary for all providers.

Every provider speaks its own JSON. The rest of the lab only sees these types:
``Message`` made of ``Block`` lists, ``Tool`` as a JSON schema, ``Response`` with ``Usage``.
One adapter per provider translates in both directions and does nothing else.

Convention for ``Usage``: ``input_tokens`` counts only *uncached* input tokens. The adapters
convert each provider's counting to this (OpenAI and Gemini include cached tokens in the
total, Anthropic does not).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import httpx

Role = Literal["user", "assistant"]
StopReason = Literal["end_turn", "tool_use", "max_tokens", "refusal", "other"]


@dataclass(frozen=True)
class Text:
    text: str
    type: Literal["text"] = "text"


@dataclass(frozen=True)
class ToolCall:
    """A tool call. ``signature`` is an opaque provider token (Gemini's ``thoughtSignature``)
    that must be sent back unchanged with the call."""

    id: str
    name: str
    arguments: dict[str, Any]
    type: Literal["tool_call"] = "tool_call"
    signature: str | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    name: str = ""  # Gemini matches results by function name
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


@dataclass(frozen=True)
class Thinking:
    """Reasoning block. ``raw`` keeps the original block, which is sent back unchanged."""

    text: str
    raw: dict[str, Any] | None = None
    type: Literal["thinking"] = "thinking"


Block = Text | ToolCall | ToolResult | Thinking


@dataclass(frozen=True)
class Message:
    role: Role
    content: tuple[Block, ...]

    @classmethod
    def user(cls, text: str) -> Message:
        return cls("user", (Text(text),))

    @classmethod
    def assistant(cls, text: str) -> Message:
        return cls("assistant", (Text(text),))

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if isinstance(b, Text))


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0  # including reasoning/thinking
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0  # subset of output_tokens, if the provider reports it

    @property
    def prompt_tokens(self) -> int:
        """Total prompt length, cached or not."""
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cache_read_tokens + other.cache_read_tokens,
            self.cache_write_tokens + other.cache_write_tokens,
            self.reasoning_tokens + other.reasoning_tokens,
        )


@dataclass(frozen=True)
class Response:
    provider: str
    model: str
    content: tuple[Block, ...]
    stop_reason: StopReason
    usage: Usage
    latency_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def text(self) -> str:
        return "".join(b.text for b in self.content if isinstance(b, Text))

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [b for b in self.content if isinstance(b, ToolCall)]

    def as_message(self) -> Message:
        return Message("assistant", self.content)

    @property
    def cost_usd(self) -> float:
        from lab.core.cost import cost_usd

        return cost_usd(self.usage, self.model)


@dataclass(frozen=True)
class HttpRequest:
    url: str
    headers: dict[str, str]
    body: dict[str, Any]


# A transport sends an HttpRequest and returns (JSON response, latency in seconds).
Transport = Callable[[HttpRequest], tuple[dict[str, Any], float]]


RETRY_STATUS = (408, 429, 500, 502, 503, 504, 529)


def httpx_transport(timeout: float = 120.0, retries: int = 5, backoff_s: float = 2.0) -> Transport:
    """The real transport: one POST with httpx, repeated when the provider is overloaded.

    Rate limits (429), overload (503, 529) and lost connections are temporary; a long recording
    should not die of one. The wait doubles with every attempt, or follows ``retry-after``. The
    latency returned is that of the successful attempt. Other errors are raised at once.
    """

    def send(req: HttpRequest) -> tuple[dict[str, Any], float]:
        for attempt in range(retries + 1):
            wait = backoff_s * 2**attempt
            t0 = time.perf_counter()
            try:
                r = httpx.post(req.url, headers=req.headers, json=req.body, timeout=timeout)
            except httpx.TransportError:
                if attempt == retries:
                    raise
                time.sleep(wait)
                continue
            latency = time.perf_counter() - t0
            if r.status_code in RETRY_STATUS and attempt < retries:
                after = r.headers.get("retry-after", "")
                time.sleep(float(after) if after.replace(".", "", 1).isdigit() else wait)
                continue
            if r.status_code >= 400:
                raise RuntimeError(f"HTTP {r.status_code} from {req.url}: {r.text[:500]}")
            return r.json(), latency
        raise AssertionError("unreachable")

    return send


class LLMClient(Protocol):
    provider: str
    model: str

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[Tool] = (),
        max_tokens: int = 1024,
    ) -> Response: ...


class HttpClient:
    """Base class: builds the request, sends it through the transport, parses the response.

    ``build_request`` and ``parse_response`` are pure functions without network access.
    Those are exactly what we test, and exactly what the lesson explains.
    """

    provider: str = ""

    def __init__(self, model: str, transport: Transport, api_key: str = "") -> None:
        self.model = model
        self.transport = transport
        self.api_key = api_key

    def build_request(
        self,
        messages: Sequence[Message],
        *,
        system: str | None,
        tools: Sequence[Tool],
        max_tokens: int,
    ) -> HttpRequest:
        raise NotImplementedError

    def parse_response(self, data: dict[str, Any], latency_s: float = 0.0) -> Response:
        raise NotImplementedError

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[Tool] = (),
        max_tokens: int = 1024,
    ) -> Response:
        req = self.build_request(messages, system=system, tools=tools, max_tokens=max_tokens)
        data, latency = self.transport(req)
        return self.parse_response(data, latency)
