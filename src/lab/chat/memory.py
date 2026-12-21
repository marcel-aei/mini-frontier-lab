"""Memory across sessions: facts the user stated, as key-value notes.

Compaction keeps a running summary inside one conversation. Memory goes further: a model call
extracts durable facts into a small store, the store is saved, and a new conversation starts with
it in the system prompt. An update ("I moved to Graz") overwrites the old value under the same key.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from lab.clients.base import LLMClient, Message, Response

MEMORY_SYSTEM = (
    "You maintain the long-term memory of a chat assistant. From the messages, extract durable "
    "facts the user stated about themselves: names, places, dates, numbers, codes, preferences. "
    "Ignore small talk, questions and facts about other people. When a fact updates an existing "
    "memory, reuse its key so the old value is replaced. Keys are short snake_case words.\n"
    'Reply with JSON only: {"memories": [{"key": "...", "value": "..."}]}. '
    'Reply {"memories": []} if there is nothing new.'
)


class MemoryStore:
    def __init__(self, items: dict[str, str] | None = None) -> None:
        raise NotImplementedError("built in the build session 02.7")

    def update(self, memories: dict[str, str]) -> None:
        raise NotImplementedError("built in the build session 02.7")

    def render(self) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def save(self, path: str | Path) -> None:
        raise NotImplementedError("built in the build session 02.7")

    @classmethod
    def load(cls, path: str | Path) -> MemoryStore:
        raise NotImplementedError("built in the build session 02.7")


def transcript(messages: Sequence[Message]) -> str:
    raise NotImplementedError("built in the build session 02.7")


def parse_memories(text: str) -> dict[str, str]:
    """``{"memories": [{"key", "value"}]}`` from a reply; anything malformed is skipped."""
    raise NotImplementedError("built in the build session 02.7")


def extract_memories(
    client: LLMClient, store: MemoryStore, messages: Sequence[Message]
) -> Response:
    """One model call: new facts from ``messages`` go into ``store``."""
    raise NotImplementedError("built in the build session 02.7")
