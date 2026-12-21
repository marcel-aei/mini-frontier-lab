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
from dataclasses import dataclass
from typing import Any, Literal

from lab.clients.anthropic import AnthropicClient
from lab.clients.base import HttpRequest, Message


@dataclass(frozen=True)
class PromptLayout:
    instructions: str
    knowledge: str = ""
    time_position: Literal["tail", "head"] = "tail"

    def system(self, notes: str = "", now: dt.datetime | None = None) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def stamp(self, text: str, now: dt.datetime | None) -> str:
        """The user message as it is sent and stored. With ``tail``, the time goes at its end."""
        raise NotImplementedError("built in the build session 02.7")


def time_line(now: dt.datetime) -> str:
    raise NotImplementedError("built in the build session 02.7")


def render(system: str | None, messages: Sequence[Message]) -> str:
    """The request as one string, in the order a provider tokenizes it."""
    raise NotImplementedError("built in the build session 02.7")


def shared_prefix(a: str, b: str) -> int:
    """Length in characters of the common prefix of ``a`` and ``b``."""
    raise NotImplementedError("built in the build session 02.7")


def simulate_cache(prompts: Sequence[str], min_tokens: int = 1024, block: int = 128) -> list[int]:
    """Cached tokens per request under automatic prefix caching.

    A request reads from the cache the longest prefix it shares with any earlier request,
    rounded down to ``block`` tokens (as OpenAI reports it for its earlier models), and only if
    that prefix has at least ``min_tokens``.
    Tokens are estimated at four bytes each.
    """
    raise NotImplementedError("built in the build session 02.7")


class AnthropicChatClient(AnthropicClient):
    """Anthropic with a second cache breakpoint at the end of the last message.

    Anthropic caches explicitly: a ``cache_control`` marker ends a cacheable prefix. With a
    marker on the newest message, turn ``t + 1`` reads turns up to ``t`` from the cache.
    """

    def __init__(self, model: str, transport, api_key: str = "", **kwargs: Any):
        raise NotImplementedError("built in the build session 02.7")

    def build_request(self, messages, *, system, tools, max_tokens) -> HttpRequest:
        raise NotImplementedError("built in the build session 02.7")


def as_text_message(message: Message) -> Message:
    """Only the text of a message, for transcripts and summaries."""
    raise NotImplementedError("built in the build session 02.7")
