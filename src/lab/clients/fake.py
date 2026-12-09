"""A fake LLM for tests and lessons: deterministic, free, offline.

``ScriptedLLM`` plays back a fixed sequence of responses and records every request.
That lets us test the tool loop without a real model randomly deciding differently.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from lab.clients.base import Block, Message, Response, Text, Tool, ToolCall, Usage


def approx_tokens(text: str) -> int:
    """Rule of thumb: about 4 bytes of UTF-8 per token. Use the model's tokenizer for real counts."""
    return max(1, len(text.encode("utf-8")) // 4)


def _message_tokens(messages: Sequence[Message], system: str | None) -> int:
    total = approx_tokens(system or "")
    for m in messages:
        for b in m.content:
            total += approx_tokens(str(b))
    return total


@dataclass
class ScriptedLLM:
    """Answers with ``script`` in order. Each entry is text or a list of blocks."""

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
            raise RuntimeError(f"ScriptedLLM: script ran out after {step} responses")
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
