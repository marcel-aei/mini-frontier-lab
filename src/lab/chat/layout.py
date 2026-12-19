"""A cache-friendly prompt layout.

Every provider caches the longest *prefix* a new request shares with an earlier one. A chat
request therefore puts its parts in order of how often they change:

1. instructions (change with a release),
2. knowledge such as project files (change rarely),
3. notes from compaction or memory (change when the context is compacted),
4. the history, append-only,
5. the new user message, with everything volatile (date, time) at its end.

One volatile value at the top, such as the current time in the first line of the system prompt,
moves the first difference to token zero and nothing is cached any more.

``AnthropicChatClient`` sets two cache breakpoints: after the system prompt and after the last
message. The second one is what makes the growing history a cache hit on the next turn.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from lab.clients.anthropic import AnthropicClient
from lab.clients.base import HttpRequest, Message, Text
from lab.clients.fake import approx_tokens


@dataclass(frozen=True)
class PromptLayout:
    instructions: str
    knowledge: str = ""
    time_position: Literal["tail", "head"] = "tail"

    def system(self, notes: str = "", now: dt.datetime | None = None) -> str:
        parts = [self.instructions, self.knowledge, notes]
        if now is not None and self.time_position == "head":
            parts.insert(0, time_line(now))
        return "\n\n".join(p for p in parts if p)

    def stamp(self, text: str, now: dt.datetime | None) -> str:
        """The user message as it is sent and stored. With ``tail``, the time goes at its end."""
        if now is None or self.time_position != "tail":
            return text
        return f"{text}\n\n[{time_line(now)}]"


def time_line(now: dt.datetime) -> str:
    return f"Current time: {now:%Y-%m-%d %H:%M:%S}"


def render(system: str | None, messages: Sequence[Message]) -> str:
    """The request as one string, in the order a provider tokenizes it."""
    parts = [f"system: {system or ''}"] + [f"{m.role}: {m.text}" for m in messages]
    return "\n".join(parts)


def shared_prefix(a: str, b: str) -> int:
    """Length in characters of the common prefix of ``a`` and ``b``."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def simulate_cache(prompts: Sequence[str], min_tokens: int = 1024, block: int = 128) -> list[int]:
    """Cached tokens per request under automatic prefix caching.

    A request reads from the cache the longest prefix it shares with any earlier request,
    rounded down to ``block`` tokens (as OpenAI reports it for its earlier models), and only if
    that prefix has at least ``min_tokens``.
    Tokens are estimated at four bytes each.
    """
    out = []
    for i, p in enumerate(prompts):
        best = max((shared_prefix(p, q) for q in prompts[:i]), default=0)
        tokens = approx_tokens(p[:best]) if best else 0
        out.append((tokens // block) * block if tokens >= min_tokens else 0)
    return out


class AnthropicChatClient(AnthropicClient):
    """Anthropic with a second cache breakpoint at the end of the last message.

    Anthropic caches explicitly: a ``cache_control`` marker ends a cacheable prefix. With a
    marker on the newest message, turn ``t + 1`` reads turns up to ``t`` from the cache.
    """

    def __init__(self, model: str, transport, api_key: str = "", **kwargs: Any):
        kwargs.setdefault("cache_system", True)
        super().__init__(model, transport, api_key, **kwargs)

    def build_request(self, messages, *, system, tools, max_tokens) -> HttpRequest:
        req = super().build_request(messages, system=system, tools=tools, max_tokens=max_tokens)
        msgs = req.body["messages"]
        if msgs and msgs[-1]["content"]:
            last = dict(msgs[-1]["content"][-1], cache_control={"type": "ephemeral"})
            msgs[-1] = {**msgs[-1], "content": [*msgs[-1]["content"][:-1], last]}
        return req


def as_text_message(message: Message) -> Message:
    """Only the text of a message, for transcripts and summaries."""
    return replace(message, content=(Text(message.text),))
