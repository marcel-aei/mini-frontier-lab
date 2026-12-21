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

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from lab.chat.memory import MemoryStore, extract_memories, transcript
from lab.clients.base import LLMClient, Message, Response
from lab.clients.fake import approx_tokens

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
        return approx_tokens(self.notes) + sum(approx_tokens(m.text) for m in self.messages)


def message_tokens(messages: Sequence[Message]) -> int:
    return sum(approx_tokens(m.text) for m in messages)


def _digest(messages: Sequence[Message]) -> str:
    text = json.dumps([[m.role, m.text] for m in messages], ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class ContextStrategy:
    budget: int | None = None
    keep: float = 0.5
    name: str = "full"
    responses: list[Response] = field(default_factory=list)  # housekeeping calls
    _memo: dict[str, Any] = field(default_factory=dict, repr=False)

    def initial_state(self) -> Any:
        return None

    def evict(self, state: Any, evicted: Sequence[Message]) -> Any:
        """What happens to evicted messages. Returns the new state."""
        return state

    def notes(self, state: Any) -> str:
        return ""

    def view(self, messages: Sequence[Message]) -> Context:
        """The context for a request whose history is ``messages``."""
        start, state = self.fit(messages)
        return Context(list(messages[start:]), self.notes(state))

    def fit(self, messages: Sequence[Message]) -> tuple[int, Any]:
        """Replay the growth of the history: where the window starts, and the state then."""
        state, start = self.initial_state(), 0
        if self.budget is None:
            return start, state
        for end in range(1, len(messages) + 1):
            if (
                approx_tokens(self.notes(state)) + message_tokens(messages[start:end])
                <= self.budget
            ):
                continue
            cut = self._cut(messages, start, end)
            if cut <= start:
                continue
            key = _digest(messages[:cut])
            if key not in self._memo:
                self._memo[key] = self.evict(state, messages[start:cut])
            state, start = self._memo[key], cut
        return start, state

    def _cut(self, messages: Sequence[Message], start: int, end: int) -> int:
        """First user message after ``start`` from which the tail fits into keep * budget."""
        assert self.budget is not None
        limit = self.keep * self.budget
        candidates = [i for i in range(start + 1, end) if messages[i].role == "user"]
        for i in candidates:
            if message_tokens(messages[i:end]) <= limit:
                return i
        return candidates[-1] if candidates else start


class FullHistory(ContextStrategy):
    def __init__(self) -> None:
        super().__init__(budget=None, name="full")


class Window(ContextStrategy):
    def __init__(self, budget: int, keep: float = 0.5) -> None:
        super().__init__(budget=budget, keep=keep, name="window")


class Compaction(ContextStrategy):
    def __init__(self, client: LLMClient, budget: int, keep: float = 0.5) -> None:
        super().__init__(budget=budget, keep=keep, name="compact")
        self.client = client

    def initial_state(self) -> str:
        return ""

    def evict(self, state: str, evicted: Sequence[Message]) -> str:
        previous = state or "(none)"
        prompt = f"Previous summary:\n{previous}\n\nMessages to compact:\n{transcript(evicted)}"
        resp = self.client.complete([Message.user(prompt)], system=COMPACT_SYSTEM, max_tokens=1024)
        self.responses.append(resp)
        return resp.text.strip()

    def notes(self, state: str) -> str:
        return f"Summary of the earlier conversation:\n{state}" if state else ""


class MemoryNotes(ContextStrategy):
    def __init__(
        self, client: LLMClient, budget: int, keep: float = 0.5, store: MemoryStore | None = None
    ) -> None:
        super().__init__(budget=budget, keep=keep, name="memory")
        self.client = client
        self.start_items = dict(store.items) if store else {}

    def initial_state(self) -> dict[str, str]:
        return dict(self.start_items)

    def evict(self, state: dict[str, str], evicted: Sequence[Message]) -> dict[str, str]:
        store = MemoryStore(state)
        self.responses.append(extract_memories(self.client, store, evicted))
        return store.items

    def notes(self, state: dict[str, str]) -> str:
        return MemoryStore(state).render()

    def flush(self, messages: Sequence[Message]) -> MemoryStore:
        """End of a session: what is still in the window goes into memory too."""
        start, state = self.fit(messages)
        store = MemoryStore(state)
        if messages[start:]:
            self.responses.append(extract_memories(self.client, store, messages[start:]))
        return store


STRATEGIES = ("full", "window", "compact", "memory")


def make_strategy(name: str, client: LLMClient | None, budget: int | None) -> ContextStrategy:
    if name == "full":
        return FullHistory()
    assert budget is not None
    if name == "window":
        return Window(budget)
    assert client is not None
    if name == "compact":
        return Compaction(client, budget)
    if name == "memory":
        return MemoryNotes(client, budget)
    raise ValueError(f"Unknown strategy {name!r}, allowed: {STRATEGIES}")
