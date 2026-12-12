"""The conversation tree.

A chat product does not store a list of messages but a tree. Editing a user message adds a
sibling instead of overwriting it, regenerating an answer adds a sibling answer, and both old
branches stay reachable. The model only ever sees one path, from the root to the active leaf.

Nodes are append-only: nothing that was sent is rewritten. That property is also what makes the
history cache-friendly (lesson 02.3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from lab.clients.base import Block, Message

ROOT = "root"


@dataclass
class Node:
    id: str
    parent: str | None
    message: Message | None  # None only for the root
    children: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        raise NotImplementedError("built in the build session 02.7")


class ConversationTree:
    def __init__(self) -> None:
        raise NotImplementedError("built in the build session 02.7")

    # --- writing -----------------------------------------------------------------------------

    def add(self, parent: str, message: Message, **meta: Any) -> str:
        """Append ``message`` below ``parent`` and make it the active leaf."""
        raise NotImplementedError("built in the build session 02.7")

    def append(self, message: Message, **meta: Any) -> str:
        """Append below the active leaf."""
        raise NotImplementedError("built in the build session 02.7")

    def edit(self, node_id: str, message: Message, **meta: Any) -> str:
        """A new version of ``node_id``: a sibling with the same parent. The old one stays."""
        raise NotImplementedError("built in the build session 02.7")

    # --- reading -----------------------------------------------------------------------------

    def parent(self, node_id: str) -> str:
        raise NotImplementedError("built in the build session 02.7")

    def path(self, node_id: str | None = None) -> list[Node]:
        """Nodes from the first message to ``node_id`` (default: the active leaf)."""
        raise NotImplementedError("built in the build session 02.7")

    def messages(self, node_id: str | None = None) -> list[Message]:
        """What the model sees: the messages on one path."""
        raise NotImplementedError("built in the build session 02.7")

    def siblings(self, node_id: str) -> list[str]:
        """All versions of a message, oldest first (the "< 2/3 >" switch in chat apps)."""
        raise NotImplementedError("built in the build session 02.7")

    def switch(self, node_id: str) -> str:
        """Show ``node_id``: the active leaf becomes its newest descendant."""
        raise NotImplementedError("built in the build session 02.7")

    def leaves(self) -> list[str]:
        raise NotImplementedError("built in the build session 02.7")

    # --- size --------------------------------------------------------------------------------

    def stored_tokens(self) -> int:
        """Tokens stored once per node."""
        raise NotImplementedError("built in the build session 02.7")

    def path_tokens(self, node_id: str | None = None) -> int:
        """Tokens of one path, which is what a request sends as history."""
        raise NotImplementedError("built in the build session 02.7")

    # --- persistence -------------------------------------------------------------------------

    def to_json(self) -> str:
        raise NotImplementedError("built in the build session 02.7")

    @classmethod
    def from_json(cls, text: str) -> ConversationTree:
        raise NotImplementedError("built in the build session 02.7")


def _block_to_dict(block: Block) -> dict[str, Any]:
    raise NotImplementedError("built in the build session 02.7")


def _block_from_dict(d: dict[str, Any]) -> Block:
    raise NotImplementedError("built in the build session 02.7")
