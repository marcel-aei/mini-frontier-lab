"""Ein Client für jedes Frontier-Modell, ohne SDK.

>>> from lab.clients import make_client
>>> client = make_client("anthropic", cassette="01/hallo-anthropic.json")  # Sample-Modus
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from lab.clients.anthropic import AnthropicClient
from lab.clients.base import (
    HttpClient,
    LLMClient,
    Message,
    Response,
    Text,
    Thinking,
    Tool,
    ToolCall,
    ToolResult,
    Usage,
    httpx_transport,
)
from lab.clients.fake import ScriptedLLM
from lab.clients.gemini import GeminiClient
from lab.clients.local import LocalClient
from lab.clients.openai import OpenAIClient
from lab.clients.recorder import RecordingTransport, ReplayTransport
from lab.clients.tools import FunctionTool, LoopResult, function_tool, run_tool_loop
from lab.core.config import get_settings
from lab.core.cost import DEFAULT_MODELS
from lab.core.mode import Mode

CLIENTS: dict[str, type[HttpClient]] = {
    "anthropic": AnthropicClient,
    "openai": OpenAIClient,
    "gemini": GeminiClient,
}


def make_client(
    provider: str,
    model: str | None = None,
    *,
    cassette: str | Path | None = None,
    mode: Mode | None = None,
    strict: bool = True,
    **kwargs,
) -> HttpClient:
    """Baut einen Client für ``provider`` mit dem Transport, den der Modus verlangt.

    * sample: spielt ``data/fixtures/<cassette>`` ab (Pflicht).
    * live: echter HTTP-Aufruf.
    * record: echter Aufruf, Antwort wird nach ``data/fixtures/<cassette>`` geschrieben.
    """
    settings = get_settings()
    mode = mode or settings.mode
    if provider == "local":
        return LocalClient(
            model or settings.local_model, httpx_transport(), base_url=settings.local_base_url
        )
    if provider not in CLIENTS:
        raise ValueError(f"Unbekannter Anbieter {provider!r}, erlaubt: {sorted(CLIENTS)} + local")
    model = model or DEFAULT_MODELS[provider]
    path = settings.fixtures_dir / cassette if cassette else None
    if mode is Mode.SAMPLE:
        if path is None:
            raise ValueError("Im Sample-Modus braucht make_client eine cassette.")
        transport = ReplayTransport(path, strict=strict)
        api_key = ""
    else:
        api_key = settings.key(provider)
        transport = httpx_transport()
        if mode is Mode.RECORD:
            if path is None:
                raise ValueError("Im Record-Modus braucht make_client eine cassette.")
            meta = {"synthetic": False, "recorded_at": dt.date.today().isoformat()}
            transport = RecordingTransport(transport, path, meta=meta)
    return CLIENTS[provider](model, transport, api_key=api_key, **kwargs)


__all__ = [
    "CLIENTS",
    "AnthropicClient",
    "FunctionTool",
    "GeminiClient",
    "LLMClient",
    "LocalClient",
    "LoopResult",
    "Message",
    "OpenAIClient",
    "Response",
    "ScriptedLLM",
    "Text",
    "Thinking",
    "Tool",
    "ToolCall",
    "ToolResult",
    "Usage",
    "function_tool",
    "make_client",
    "run_tool_loop",
]
