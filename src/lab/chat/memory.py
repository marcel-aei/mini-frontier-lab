"""Memory across sessions: facts the user stated, as key-value notes.

Compaction keeps a running summary inside one conversation. Memory goes further: a model call
extracts durable facts into a small store, the store is saved, and a new conversation starts with
it in the system prompt. An update ("I moved to Graz") overwrites the old value under the same key.
"""

from __future__ import annotations

import json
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
        self.items: dict[str, str] = dict(items or {})

    def update(self, memories: dict[str, str]) -> None:
        self.items.update(memories)

    def render(self) -> str:
        if not self.items:
            return ""
        lines = "\n".join(f"- {k}: {v}" for k, v in self.items.items())
        return f"Memory: facts the user told you in earlier messages.\n{lines}"

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.items, indent=1, ensure_ascii=False) + "\n", "utf-8")

    @classmethod
    def load(cls, path: str | Path) -> MemoryStore:
        return cls(json.loads(Path(path).read_text("utf-8")))


def transcript(messages: Sequence[Message]) -> str:
    return "\n".join(f"{m.role.capitalize()}: {m.text}" for m in messages if m.text)


def parse_memories(text: str) -> dict[str, str]:
    """``{"memories": [{"key", "value"}]}`` from a reply; anything malformed is skipped."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    items = data.get("memories", []) if isinstance(data, dict) else []
    out = {}
    for item in items:
        if isinstance(item, dict) and item.get("key") and item.get("value") is not None:
            out[str(item["key"])] = str(item["value"])
    return out


def extract_memories(
    client: LLMClient, store: MemoryStore, messages: Sequence[Message]
) -> Response:
    """One model call: new facts from ``messages`` go into ``store``."""
    known = json.dumps(store.items, ensure_ascii=False)
    prompt = f"Current memories: {known}\n\nMessages:\n{transcript(messages)}"
    resp = client.complete([Message.user(prompt)], system=MEMORY_SYSTEM, max_tokens=1024)
    store.update(parse_memories(resp.text))
    return resp
