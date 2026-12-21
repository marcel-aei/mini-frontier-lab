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

import json
import time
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
    own = http is None
    http = http or httpx.Client()
    t0 = time.perf_counter()
    try:
        with http.stream("POST", req.url, headers=req.headers, json=req.body, timeout=timeout) as r:
            if r.status_code >= 400:
                r.read()
                raise RuntimeError(f"HTTP {r.status_code} from {req.url}: {r.text[:500]}")
            data: list[str] = []
            for line in r.iter_lines():
                if line.startswith("data:"):
                    data.append(line[5:].strip())
                elif not line.strip() and data:
                    yield time.perf_counter() - t0, "\n".join(data)
                    data = []
            if data:
                yield time.perf_counter() - t0, "\n".join(data)
    finally:
        if own:
            http.close()


def stream_request(client: HttpClient, req: HttpRequest) -> HttpRequest:
    """Turn a normal request of ``client`` into a streaming one."""
    if client.provider == "gemini":
        url = req.url.replace(":generateContent", ":streamGenerateContent") + "?alt=sse"
        return HttpRequest(url, req.headers, req.body)
    return HttpRequest(req.url, req.headers, {**req.body, "stream": True})


@dataclass
class _Assembler:
    """Collects the events of one stream into the provider's non-streaming response format."""

    provider: str
    text: list[str] = field(default_factory=list)
    final: dict[str, Any] = field(default_factory=dict)

    def feed(self, event: dict[str, Any]) -> str:
        """Returns the text delta in ``event`` ("" if none) and remembers usage and stop."""
        handler = getattr(self, f"_{self.provider}")
        delta = handler(event)
        self.text.append(delta)
        return delta

    def _anthropic(self, e: dict[str, Any]) -> str:
        match e.get("type"):
            case "message_start":
                self.final = dict(e["message"], content=[])
            case "content_block_delta" if e["delta"].get("type") == "text_delta":
                return e["delta"]["text"]
            case "message_delta":
                self.final["stop_reason"] = e["delta"].get("stop_reason")
                usage = dict(self.final.get("usage", {}))
                usage.update({k: v for k, v in e.get("usage", {}).items() if v is not None})
                self.final["usage"] = usage
        return ""

    def _openai(self, e: dict[str, Any]) -> str:
        match e.get("type"):
            case "response.output_text.delta":
                return e["delta"]
            case "response.completed" | "response.incomplete":
                self.final = e["response"]
        return ""

    def _gemini(self, e: dict[str, Any]) -> str:
        cand = (e.get("candidates") or [{}])[0]
        if e.get("usageMetadata"):
            self.final["usageMetadata"] = e["usageMetadata"]
        if cand.get("finishReason"):
            self.final["finishReason"] = cand["finishReason"]
        parts = (cand.get("content") or {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts if not p.get("thought"))

    def raw(self) -> dict[str, Any]:
        text = "".join(self.text)
        if self.provider == "anthropic":
            return dict(self.final, content=[{"type": "text", "text": text}])
        if self.provider == "gemini":
            cand = {"content": {"role": "model", "parts": [{"text": text}]}}
            if "finishReason" in self.final:
                cand["finishReason"] = self.final["finishReason"]
            return {"candidates": [cand], "usageMetadata": self.final.get("usageMetadata", {})}
        return self.final


def stream(
    client: HttpClient,
    messages: Sequence[Message],
    *,
    system: str | None = None,
    max_tokens: int = 1024,
) -> Iterator[TextDelta | StreamEnd]:
    """Stream one answer. Cassette transports replay recorded events, live mode uses httpx."""
    req = client.build_request(messages, system=system, tools=(), max_tokens=max_tokens)
    req = stream_request(client, req)
    send = getattr(client.transport, "stream", None) or httpx_stream
    events = send(req)
    assembler = _Assembler(client.provider)
    t = 0.0
    try:
        for t, data in events:
            try:
                event = json.loads(data)
            except json.JSONDecodeError:
                continue  # e.g. "[DONE]"
            delta = assembler.feed(event)
            if delta:
                yield TextDelta(delta, t)
    finally:
        close = getattr(events, "close", None)
        if close:
            close()  # on cancel: closes the HTTP connection to the provider
    yield StreamEnd(client.parse_response(assembler.raw(), latency_s=t), t)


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
    deltas: list[TextDelta] = []
    response = None
    for ev in events:
        if isinstance(ev, StreamEnd):
            response = ev.response
            break
        deltas.append(ev)
        if cancel_after is not None and sum(len(d.text) for d in deltas) >= cancel_after:
            close = getattr(events, "close", None)
            if close:
                close()
            break
    text = "".join(d.text for d in deltas)
    ttft = deltas[0].t if deltas else None
    return StreamResult(text, response, response is None, ttft, deltas)
