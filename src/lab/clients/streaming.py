"""Streaming without an SDK: server-sent events from three providers.

With ``stream: true`` the answer arrives as a sequence of server-sent events (SSE): lines
``data: {...}`` separated by blank lines. Each provider names its events differently:

* Anthropic: ``content_block_delta`` with ``text_delta``, usage in ``message_start`` and
  ``message_delta``.
* OpenAI Responses: ``response.output_text.delta``, the full response in ``response.completed``.
* Gemini: ``:streamGenerateContent?alt=sse``, every event is a small ``GenerateContentResponse``.

``stream`` yields ``TextDelta`` events and finally one ``StreamEnd`` with the assembled
``Response``. Stopping the iteration early closes the connection: that is how a chat app cancels.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

from lab.clients.base import HttpClient, HttpRequest, Message, Response

# A stream transport sends a request and yields (seconds since the request, SSE data string).
StreamEvents = Iterator[tuple[float, str]]


@dataclass(frozen=True)
class TextDelta:
    text: str
    t: float  # seconds since the request was sent


@dataclass(frozen=True)
class StreamEnd:
    response: Response
    t: float


def httpx_stream(
    req: HttpRequest, timeout: float = 120.0, http: httpx.Client | None = None
) -> StreamEvents:
    """The real stream transport: one POST, then SSE ``data:`` payloads as they arrive."""
    raise NotImplementedError("built in the build session 02.7")


def stream_request(client: HttpClient, req: HttpRequest) -> HttpRequest:
    """Turn a normal request of ``client`` into a streaming one."""
    raise NotImplementedError("built in the build session 02.7")


@dataclass
class _Assembler:
    """Collects the events of one stream into the provider's non-streaming response format."""

    provider: str
    text: list[str] = field(default_factory=list)
    final: dict[str, Any] = field(default_factory=dict)

    def feed(self, event: dict[str, Any]) -> str:
        """Returns the text delta in ``event`` ("" if none) and remembers usage and stop."""
        raise NotImplementedError("built in the build session 02.7")

    def _anthropic(self, e: dict[str, Any]) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def _openai(self, e: dict[str, Any]) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def _gemini(self, e: dict[str, Any]) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def raw(self) -> dict[str, Any]:
        raise NotImplementedError("built in the build session 02.7")


def stream(
    client: HttpClient,
    messages: Sequence[Message],
    *,
    system: str | None = None,
    max_tokens: int = 1024,
) -> Iterator[TextDelta | StreamEnd]:
    """Stream one answer. Cassette transports replay recorded events, live mode uses httpx."""
    raise NotImplementedError("built in the build session 02.7")


@dataclass
class StreamResult:
    text: str
    response: Response | None  # None if cancelled: no final usage arrived
    cancelled: bool
    ttft_s: float | None
    deltas: list[TextDelta]


def collect(
    events: Iterator[TextDelta | StreamEnd], cancel_after: int | None = None
) -> StreamResult:
    """Consume a stream. With ``cancel_after`` characters the stream is closed early."""
    raise NotImplementedError("built in the build session 02.7")
