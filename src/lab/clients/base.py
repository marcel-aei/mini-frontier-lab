"""Ein gemeinsames Vokabular für alle Anbieter.

Jeder Anbieter spricht sein eigenes JSON. Der Rest des Labs sieht nur diese Typen:
``Message`` aus ``Block``-Listen, ``Tool`` als JSON-Schema, ``Response`` mit ``Usage``.
Ein Adapter pro Anbieter übersetzt in beide Richtungen und macht sonst nichts.

Konvention für ``Usage``: ``input_tokens`` zählt nur die *ungecachten* Eingabetokens.
Die Adapter rechnen die Zählweise der Anbieter darauf um (OpenAI und Gemini zählen gecachte
Tokens in der Gesamtzahl mit, Anthropic nicht).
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
    id: str
    name: str
    arguments: dict[str, Any]
    type: Literal["tool_call"] = "tool_call"


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    content: str
    name: str = ""  # Gemini ordnet Ergebnisse über den Namen zu
    is_error: bool = False
    type: Literal["tool_result"] = "tool_result"


@dataclass(frozen=True)
class Thinking:
    """Reasoning-Block. ``raw`` hält den Originalblock, der unverändert zurückgeschickt wird."""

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
    output_tokens: int = 0  # inklusive Reasoning/Thinking
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    reasoning_tokens: int = 0  # Teilmenge von output_tokens, falls der Anbieter sie ausweist

    @property
    def prompt_tokens(self) -> int:
        """Gesamte Länge des Prompts, egal ob gecacht oder nicht."""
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


# Ein Transport schickt eine HttpRequest ab und liefert (JSON-Antwort, Latenz in Sekunden).
Transport = Callable[[HttpRequest], tuple[dict[str, Any], float]]


def httpx_transport(timeout: float = 120.0) -> Transport:
    """Der echte Transport: ein POST mit httpx, sonst nichts."""

    def send(req: HttpRequest) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        r = httpx.post(req.url, headers=req.headers, json=req.body, timeout=timeout)
        latency = time.perf_counter() - t0
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code} von {req.url}: {r.text[:500]}")
        return r.json(), latency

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
    """Basisklasse: baut die Anfrage, schickt sie über den Transport, parst die Antwort.

    ``build_request`` und ``parse_response`` sind reine Funktionen ohne Netzwerk.
    Genau die testen wir, und genau die erklärt die Lektion.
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
