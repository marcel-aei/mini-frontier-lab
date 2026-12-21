"""What goes into the context when the conversation no longer fits: four strategies.

* ``FullHistory``: everything, no budget. The reference.
* ``Window``: the newest messages that fit, the rest is dropped.
* ``Compaction``: older messages are replaced by a running summary written by the model.
* ``MemoryNotes``: facts from older messages go into a key-value memory, the rest is dropped.

All four work the same way. When the history exceeds ``budget`` tokens, the oldest messages are
evicted until the newest part fits into ``keep * budget``, starting at a user message. What
happens to the evicted messages is the only difference between the strategies.

``view`` is a pure function of the messages on a path. Its model calls are memoized by the
evicted prefix, so the same path never pays twice and a branch reuses the summary of its trunk.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from lab.chat.memory import MemoryStore
from lab.clients.base import LLMClient, Message, Response

COMPACT_SYSTEM = (
    "You compact the history of a chat assistant. Write a summary that replaces the older "
    "messages. Keep every fact the user stated about themselves: names, places, dates, numbers "
    "and codes, with their exact values. When a fact changed, keep only the latest value. "
    "Leave out small talk and general advice. Write in the third person, at most 200 words."
)


@dataclass
class Context:
    messages: list[Message]
    notes: str = ""  # summary or memory, goes into the system prompt

    @property
    def tokens(self) -> int:
        raise NotImplementedError("built in the build session 02.7")


def message_tokens(messages: Sequence[Message]) -> int:
    raise NotImplementedError("built in the build session 02.7")


def _digest(messages: Sequence[Message]) -> str:
    raise NotImplementedError("built in the build session 02.7")


@dataclass
class ContextStrategy:
    budget: int | None = None
    keep: float = 0.5
    name: str = "full"
    responses: list[Response] = field(default_factory=list)  # housekeeping calls
    _memo: dict[str, Any] = field(default_factory=dict, repr=False)

    def initial_state(self) -> Any:
        raise NotImplementedError("built in the build session 02.7")

    def evict(self, state: Any, evicted: Sequence[Message]) -> Any:
        """What happens to evicted messages. Returns the new state."""
        raise NotImplementedError("built in the build session 02.7")

    def notes(self, state: Any) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def view(self, messages: Sequence[Message]) -> Context:
        """The context for a request whose history is ``messages``."""
        raise NotImplementedError("built in the build session 02.7")

    def fit(self, messages: Sequence[Message]) -> tuple[int, Any]:
        """Replay the growth of the history: where the window starts, and the state then."""
        raise NotImplementedError("built in the build session 02.7")

    def _cut(self, messages: Sequence[Message], start: int, end: int) -> int:
        """First user message after ``start`` from which the tail fits into keep * budget."""
        raise NotImplementedError("built in the build session 02.7")


class FullHistory(ContextStrategy):
    def __init__(self) -> None:
        raise NotImplementedError("built in the build session 02.7")


class Window(ContextStrategy):
    def __init__(self, budget: int, keep: float = 0.5) -> None:
        raise NotImplementedError("built in the build session 02.7")


class Compaction(ContextStrategy):
    def __init__(self, client: LLMClient, budget: int, keep: float = 0.5) -> None:
        raise NotImplementedError("built in the build session 02.7")

    def initial_state(self) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def evict(self, state: str, evicted: Sequence[Message]) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def notes(self, state: str) -> str:
        raise NotImplementedError("built in the build session 02.7")


class MemoryNotes(ContextStrategy):
    def __init__(
        self, client: LLMClient, budget: int, keep: float = 0.5, store: MemoryStore | None = None
    ) -> None:
        raise NotImplementedError("built in the build session 02.7")

    def initial_state(self) -> dict[str, str]:
        raise NotImplementedError("built in the build session 02.7")

    def evict(self, state: dict[str, str], evicted: Sequence[Message]) -> dict[str, str]:
        raise NotImplementedError("built in the build session 02.7")

    def notes(self, state: dict[str, str]) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def flush(self, messages: Sequence[Message]) -> MemoryStore:
        """End of a session: what is still in the window goes into memory too."""
        raise NotImplementedError("built in the build session 02.7")


STRATEGIES = ("full", "window", "compact", "memory")


def make_strategy(name: str, client: LLMClient | None, budget: int | None) -> ContextStrategy:
    raise NotImplementedError("built in the build session 02.7")
