"""The conversation tree.

A chat product does not store a list of messages but a tree. Editing a user message adds a
sibling instead of overwriting it, regenerating an answer adds a sibling answer, and both old
branches stay reachable. The model only ever sees one path, from the root to the active leaf.

Nodes are append-only: nothing that was sent is rewritten. That property is also what makes the
history cache-friendly (lesson 02.3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from lab.clients.base import Block, Message, Text, Thinking, ToolCall, ToolResult
from lab.clients.fake import approx_tokens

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
        return approx_tokens(self.message.text) if self.message else 0


class ConversationTree:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {ROOT: Node(ROOT, None, None)}
        self.active = ROOT
        self._next = 1

    # --- writing -----------------------------------------------------------------------------

    def add(self, parent: str, message: Message, **meta: Any) -> str:
        """Append ``message`` below ``parent`` and make it the active leaf."""
        if parent not in self.nodes:
            raise KeyError(f"No node {parent!r}")
        node_id = f"n{self._next}"
        self._next += 1
        self.nodes[node_id] = Node(node_id, parent, message, meta=dict(meta))
        self.nodes[parent].children.append(node_id)
        self.active = node_id
        return node_id

    def append(self, message: Message, **meta: Any) -> str:
        """Append below the active leaf."""
        return self.add(self.active, message, **meta)

    def edit(self, node_id: str, message: Message, **meta: Any) -> str:
        """A new version of ``node_id``: a sibling with the same parent. The old one stays."""
        return self.add(self.parent(node_id), message, **meta)

    # --- reading -----------------------------------------------------------------------------

    def parent(self, node_id: str) -> str:
        parent = self.nodes[node_id].parent
        if parent is None:
            raise ValueError("The root has no parent")
        return parent

    def path(self, node_id: str | None = None) -> list[Node]:
        """Nodes from the first message to ``node_id`` (default: the active leaf)."""
        out = []
        current: str | None = node_id or self.active
        while current is not None and current != ROOT:
            node = self.nodes[current]
            out.append(node)
            current = node.parent
        return out[::-1]

    def messages(self, node_id: str | None = None) -> list[Message]:
        """What the model sees: the messages on one path."""
        return [n.message for n in self.path(node_id) if n.message is not None]

    def siblings(self, node_id: str) -> list[str]:
        """All versions of a message, oldest first (the "< 2/3 >" switch in chat apps)."""
        return list(self.nodes[self.parent(node_id)].children)

    def switch(self, node_id: str) -> str:
        """Show ``node_id``: the active leaf becomes its newest descendant."""
        current = node_id
        while self.nodes[current].children:
            current = self.nodes[current].children[-1]
        self.active = current
        return current

    def leaves(self) -> list[str]:
        return [i for i, n in self.nodes.items() if not n.children and i != ROOT]

    # --- size --------------------------------------------------------------------------------

    def stored_tokens(self) -> int:
        """Tokens stored once per node."""
        return sum(n.tokens for n in self.nodes.values())

    def path_tokens(self, node_id: str | None = None) -> int:
        """Tokens of one path, which is what a request sends as history."""
        return sum(n.tokens for n in self.path(node_id))

    # --- persistence -------------------------------------------------------------------------

    def to_json(self) -> str:
        nodes = [
            {
                "id": n.id,
                "parent": n.parent,
                "role": n.message.role if n.message else None,
                "content": [_block_to_dict(b) for b in n.message.content] if n.message else [],
                "meta": n.meta,
            }
            for n in self.nodes.values()
            if n.id != ROOT
        ]
        return json.dumps({"active": self.active, "nodes": nodes}, ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, text: str) -> ConversationTree:
        data = json.loads(text)
        tree = cls()
        for item in data["nodes"]:
            message = Message(item["role"], tuple(_block_from_dict(b) for b in item["content"]))
            tree.nodes[item["id"]] = Node(item["id"], item["parent"], message, meta=item["meta"])
            tree.nodes[item["parent"]].children.append(item["id"])
            tree._next = max(tree._next, int(item["id"][1:]) + 1)
        tree.active = data["active"]
        return tree


def _block_to_dict(block: Block) -> dict[str, Any]:
    match block:
        case Text(text=t):
            return {"type": "text", "text": t}
        case Thinking(text=t, raw=raw):
            return {"type": "thinking", "text": t, "raw": raw}
        case ToolCall(id=i, name=n, arguments=a, signature=s):
            return {"type": "tool_call", "id": i, "name": n, "arguments": a, "signature": s}
        case ToolResult(call_id=i, content=c, name=n, is_error=e):
            return {"type": "tool_result", "call_id": i, "content": c, "name": n, "is_error": e}
    raise TypeError(f"Unknown block: {block!r}")


def _block_from_dict(d: dict[str, Any]) -> Block:
    match d["type"]:
        case "text":
            return Text(d["text"])
        case "thinking":
            return Thinking(d["text"], raw=d.get("raw"))
        case "tool_call":
            return ToolCall(d["id"], d["name"], d["arguments"], signature=d.get("signature"))
        case "tool_result":
            return ToolResult(
                d["call_id"], d["content"], d.get("name", ""), d.get("is_error", False)
            )
    raise ValueError(f"Unknown block type {d['type']!r}")
