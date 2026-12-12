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

from lab.chat.context import ContextStrategy
from lab.chat.layout import PromptLayout
from lab.clients.base import HttpClient, Response
from lab.clients.streaming import StreamResult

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
        raise NotImplementedError("built in the build session 02.7")

    def ingest(self, user: str, assistant: str) -> None:
        """Add a finished exchange without calling the model (imported history)."""
        raise NotImplementedError("built in the build session 02.7")

    def context(self, user_node: str, now: dt.datetime | None = None):
        """System prompt and messages for the request that answers ``user_node``."""
        raise NotImplementedError("built in the build session 02.7")

    def send(self, text: str, *, parent: str | None = None) -> Response:
        raise NotImplementedError("built in the build session 02.7")

    def edit(self, node_id: str, text: str) -> Response:
        """A new version of the user message ``node_id``. The old branch stays in the tree."""
        raise NotImplementedError("built in the build session 02.7")

    def regenerate(self, node_id: str | None = None) -> Response:
        """A new answer to the user message above ``node_id`` (default: the active answer)."""
        raise NotImplementedError("built in the build session 02.7")

    def _answer(self, user: str, now: dt.datetime | None) -> Response:
        raise NotImplementedError("built in the build session 02.7")

    def stream(self, text: str, *, cancel_after: int | None = None) -> StreamResult:
        """Like ``send``, but streamed. A cancelled answer is stored as far as it got."""
        raise NotImplementedError("built in the build session 02.7")

    @property
    def all_responses(self) -> list[Response]:
        """Answers plus housekeeping calls of the strategy (summaries, memory)."""
        raise NotImplementedError("built in the build session 02.7")

    @property
    def cost_usd(self) -> float:
        raise NotImplementedError("built in the build session 02.7")
