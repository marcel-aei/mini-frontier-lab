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
        return self.first - self.due

    @property
    def between(self) -> float:
        """The part of the waiting that is not the engine's: network and gateway. The two clocks are
        never compared, only a duration on one with a duration on the other."""
        return self.waiting - self.engine_first

    @property
    def writing(self) -> float:
        return self.end - self.first

    @property
    def pace(self) -> float:
        """Seconds per token after the first."""
        return self.writing / max(1, self.tokens - 1)


@dataclass(frozen=True)
class Trace:
    """A task's requests in order. The time between them belongs to the caller's tools."""

    task: str
    spans: tuple[Span, ...]

    @property
    def shape(self) -> tuple[int, int]:
        """(requests, reply tokens): tasks of the same shape ask the same of the engine."""
        return len(self.spans), sum(s.tokens for s in self.spans)

    @property
    def waiting(self) -> float:
        return sum(s.waiting for s in self.spans)

    @property
    def writing(self) -> float:
        return sum(s.writing for s in self.spans)

    @property
    def seconds(self) -> float:
        return self.waiting + self.writing


def traces(caller: Iterable[Mapping], gateway: Iterable[Mapping], cls: str) -> list[Trace]:
    """The answered tasks of class ``cls`` by the time they arrived. A request whose id the gateway
    does not know is an error: a trace with a hole explains nothing."""
    seen = {x["id"]: x for x in gateway}
    tasks: dict[str, list[Span]] = defaultdict(list)
    for x in caller:
        if x["status"] != 200:
            continue
        line, usage = seen[x["id"]], x["usage"]
        if line["class"] != cls:
            continue
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        tasks[x["id"].rsplit(".", 1)[0]].append(
            Span(x["id"], x["due"], x["first"], x["end"], line["first"], line["replica"],
                 usage["completion_tokens"], cached / usage["prompt_tokens"]))  # fmt: skip
    found = [Trace(t, tuple(sorted(s, key=lambda s: s.due))) for t, s in tasks.items()]
    return sorted(found, key=lambda t: t.spans[0].due)
