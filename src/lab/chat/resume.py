"""Resumable streams: the generation writes into a log, clients read from an offset.

A browser tab that loses its connection should not restart the answer, which would cost the
tokens again and produce a different text. Chat products therefore decouple the generation from
the connection. The server consumes the model's stream into a log with numbered events. A
client reads from the log; after a reconnect it sends the number of the last event it saw
(``Last-Event-ID`` in SSE) and receives only what came after.

Cancelling is the opposite direction: the client asks the server to stop, the server closes the
model's stream, and the log keeps the partial answer.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Literal

from lab.clients.base import Response
from lab.clients.streaming import StreamEnd, TextDelta


@dataclass
class StreamLog:
    deltas: list[str] = field(default_factory=list)
    status: Literal["running", "done", "cancelled"] = "running"
    response: Response | None = None

    def pump(self, events: Iterator[TextDelta | StreamEnd], cancel_at: int | None = None) -> None:
        """Server side: write the model's events into the log, or stop at event ``cancel_at``."""
        raise NotImplementedError("built in the build session 02.7")

    def read(self, last_event_id: int = 0, limit: int | None = None) -> list[tuple[int, str]]:
        """Client side: events after ``last_event_id`` as (id, text), ids start at 1."""
        raise NotImplementedError("built in the build session 02.7")

    @property
    def text(self) -> str:
        raise NotImplementedError("built in the build session 02.7")


def read_with_reconnects(log: StreamLog, drops: list[int]) -> tuple[str, int]:
    """A client whose connection drops after each number of events in ``drops``.

    Returns the text it assembled and how many connections it needed.
    """
    raise NotImplementedError("built in the build session 02.7")
