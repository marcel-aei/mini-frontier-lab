"""One task's way through the platform, put together from two logs (lesson 15.10).

The caller writes when a request was due, sent, answered first and finished; the gateway writes when
it came in, where it went and when the engine's first token passed. Both know the request only by its
id, so the id is what joins them. Neither holds a word of the text: a trace explains a late answer
by times and counts, and can be kept without keeping what a person wrote.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    """One request. Times in seconds on the caller's clock."""

    id: str
    due: float
    first: float
    end: float
    engine_first: float  # from the gateway's receipt to the engine's first token
    replica: str
    tokens: int
    cached: float  # share of the prompt that was in the engine's cache

    @property
    def waiting(self) -> float:
        """Until the first token: the queue, the prompt, and the way through the platform."""
        raise NotImplementedError

    @property
    def between(self) -> float:
        """The part of the waiting that is not the engine's: network and gateway. The two clocks are
        never compared, only a duration on one with a duration on the other."""
        raise NotImplementedError

    @property
    def writing(self) -> float:
        raise NotImplementedError

    @property
    def pace(self) -> float:
        """Seconds per token after the first."""
        raise NotImplementedError


@dataclass(frozen=True)
class Trace:
    """A task's requests in order. The time between them belongs to the caller's tools."""

    task: str
    spans: tuple[Span, ...]

    @property
    def shape(self) -> tuple[int, int]:
        """(requests, reply tokens): tasks of the same shape ask the same of the engine."""
        raise NotImplementedError

    @property
    def waiting(self) -> float:
        raise NotImplementedError

    @property
    def writing(self) -> float:
        raise NotImplementedError

    @property
    def seconds(self) -> float:
        raise NotImplementedError


def traces(caller: Iterable[Mapping], gateway: Iterable[Mapping], cls: str) -> list[Trace]:
    """The answered tasks of class ``cls`` by the time they arrived. A request whose id the gateway
    does not know is an error: a trace with a hole explains nothing."""
    raise NotImplementedError
