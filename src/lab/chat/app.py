"""The chat app: a conversation tree, a prompt layout, a context strategy and a client.

    app = ChatApp(client, strategy=Compaction(client, budget=4000))
    app.send("Hello")              # a new turn on the active branch
    app.edit(node_id, "Hi")        # a sibling of a user message, answered again
    app.regenerate()               # a sibling of the last answer
    app.stream("Tell me more", cancel_after=200)

Every request is built the same way: the path from the root to the new user message, through
the context strategy, into the layout. The answer becomes a node with its usage and cost.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from dataclasses import asdict

from lab.chat.context import ContextStrategy, FullHistory
from lab.chat.layout import PromptLayout
from lab.chat.tree import ConversationTree
from lab.clients.base import HttpClient, Message, Response
from lab.clients.streaming import StreamResult, collect, stream

INSTRUCTIONS = (
    "You are the chat assistant of the Mini Frontier Lab. Answer concisely and precisely, "
    "in at most three sentences unless the user asks for more. Start with the answer, without "
    "openers. When the user tells you something about themselves, remember it for later."
)


class ChatApp:
    def __init__(
        self,
        client: HttpClient,
        *,
        layout: PromptLayout | None = None,
        strategy: ContextStrategy | None = None,
        clock: Callable[[], dt.datetime] | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self.client = client
        self.layout = layout or PromptLayout(INSTRUCTIONS)
        self.strategy = strategy or FullHistory()
        self.clock = clock
        self.max_tokens = max_tokens
        self.tree = ConversationTree()
        self.responses: list[Response] = []

    def ingest(self, user: str, assistant: str) -> None:
        """Add a finished exchange without calling the model (imported history)."""
        self.tree.append(Message.user(user))
        self.tree.append(Message.assistant(assistant))

    def context(self, user_node: str, now: dt.datetime | None = None):
        """System prompt and messages for the request that answers ``user_node``."""
        ctx = self.strategy.view(self.tree.messages(user_node))
        return self.layout.system(ctx.notes, now), ctx.messages

    def send(self, text: str, *, parent: str | None = None) -> Response:
        now = self.clock() if self.clock else None
        user = self.tree.add(parent or self.tree.active, Message.user(self.layout.stamp(text, now)))
        return self._answer(user, now)

    def edit(self, node_id: str, text: str) -> Response:
        """A new version of the user message ``node_id``. The old branch stays in the tree."""
        return self.send(text, parent=self.tree.parent(node_id))

    def regenerate(self, node_id: str | None = None) -> Response:
        """A new answer to the user message above ``node_id`` (default: the active answer)."""
        node = self.tree.nodes[node_id or self.tree.active]
        user = (
            node.id if node.message and node.message.role == "user" else self.tree.parent(node.id)
        )
        return self._answer(user, self.clock() if self.clock else None)

    def _answer(self, user: str, now: dt.datetime | None) -> Response:
        system, messages = self.context(user, now)
        resp = self.client.complete(messages, system=system, max_tokens=self.max_tokens)
        self.responses.append(resp)
        self.tree.add(user, resp.as_message(), usage=asdict(resp.usage), cost_usd=resp.cost_usd)
        return resp

    def stream(self, text: str, *, cancel_after: int | None = None) -> StreamResult:
        """Like ``send``, but streamed. A cancelled answer is stored as far as it got."""
        now = self.clock() if self.clock else None
        user = self.tree.append(Message.user(self.layout.stamp(text, now)))
        system, messages = self.context(user, now)
        events = stream(self.client, messages, system=system, max_tokens=self.max_tokens)
        result = collect(events, cancel_after=cancel_after)
        meta: dict = {"cancelled": result.cancelled, "ttft_s": result.ttft_s}
        if result.response is not None:
            self.responses.append(result.response)
            meta.update(usage=asdict(result.response.usage), cost_usd=result.response.cost_usd)
        self.tree.add(user, Message.assistant(result.text), **meta)
        return result

    @property
    def all_responses(self) -> list[Response]:
        """Answers plus housekeeping calls of the strategy (summaries, memory)."""
        return self.responses + self.strategy.responses

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.all_responses)
