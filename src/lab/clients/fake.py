"""Ein Fake-LLM für Tests und Lektionen: deterministisch, kostenlos, ohne Netz.

``ScriptedLLM`` spielt eine feste Folge von Antworten ab und merkt sich jede Anfrage.
So testen wir den Tool-Loop, ohne dass ein echtes Modell zufällig anders entscheidet.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from lab.clients.base import Block, Message, Response, Text, Tool, ToolCall, Usage


def approx_tokens(text: str) -> int:
    """Faustregel: etwa 4 Bytes UTF-8 pro Token. Für echte Zahlen den Tokenizer des Modells nutzen."""
    return max(1, len(text.encode("utf-8")) // 4)


def _message_tokens(messages: Sequence[Message], system: str | None) -> int:
    total = approx_tokens(system or "")
    for m in messages:
        for b in m.content:
            total += approx_tokens(str(b))
    return total


@dataclass
class ScriptedLLM:
    """Antwortet der Reihe nach mit ``script``. Jeder Eintrag ist Text oder eine Liste von Blöcken."""

    script: list[str | list[Block]]
    model: str = "fake"
    provider: str = "fake"
    requests: list[dict] = field(default_factory=list)

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[Tool] = (),
        max_tokens: int = 1024,
    ) -> Response:
        step = len(self.requests)
        self.requests.append({"messages": list(messages), "system": system, "tools": list(tools)})
        if step >= len(self.script):
            raise RuntimeError(f"ScriptedLLM: Skript nach {step} Antworten zu Ende")
        item = self.script[step]
        blocks: tuple[Block, ...] = (Text(item),) if isinstance(item, str) else tuple(item)
        has_calls = any(isinstance(b, ToolCall) for b in blocks)
        out_tokens = sum(approx_tokens(str(b)) for b in blocks)
        return Response(
            provider=self.provider,
            model=self.model,
            content=blocks,
            stop_reason="tool_use" if has_calls else "end_turn",
            usage=Usage(_message_tokens(messages, system), out_tokens),
        )
