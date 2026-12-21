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
        for ev in events:
            if isinstance(ev, StreamEnd):
                self.response, self.status = ev.response, "done"
                return
            self.deltas.append(ev.text)
            if cancel_at is not None and len(self.deltas) >= cancel_at:
                close = getattr(events, "close", None)
                if close:
                    close()  # closes the HTTP stream to the provider
                self.status = "cancelled"
                return

    def read(self, last_event_id: int = 0, limit: int | None = None) -> list[tuple[int, str]]:
        """Client side: events after ``last_event_id`` as (id, text), ids start at 1."""
        end = len(self.deltas) if limit is None else min(len(self.deltas), last_event_id + limit)
        return [(i + 1, self.deltas[i]) for i in range(last_event_id, end)]

    @property
    def text(self) -> str:
        return "".join(self.deltas)


def read_with_reconnects(log: StreamLog, drops: list[int]) -> tuple[str, int]:
    """A client whose connection drops after each number of events in ``drops``.

    Returns the text it assembled and how many connections it needed.
    """
    last, parts, connections = 0, [], 0
    for limit in [*drops, None]:
        connections += 1
        events = log.read(last, limit)
        parts += [text for _, text in events]
        if events:
            last = events[-1][0]
        if last >= len(log.deltas):
            break
    return "".join(parts), connections
