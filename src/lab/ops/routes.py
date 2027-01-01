"""Where a request may go when everything works, and when something does not.

The customer's two kinds of data decide more than any latency does. The installer batches may be
processed only on systems the customer controls (chapter 06), so for them an API is no fallback,
whatever is broken: they wait, and what cannot wait goes to a person. The chat and the tickets may
go to the API and do so for its price; the customer's own model stands in when the API is down,
if a GPU is running.

``ALLOWED`` is the rule, ``PREFERRED`` the choice inside it. ``route`` never returns a place that is
not allowed, and a class it does not know may go nowhere but to a person.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass

OWN, API, WAIT, PERSON = "own", "api", "wait", "person"

ALLOWED: dict[str, frozenset[str]] = {
    "chat": frozenset({OWN, API}),
    "agent": frozenset({OWN, API}),
    "batch": frozenset({OWN}),
}
PREFERRED: dict[str, tuple[str, ...]] = {"chat": (API, OWN), "agent": (API, OWN), "batch": (OWN,)}


@dataclass(frozen=True)
class Decision:
    to: str
    why: str


def route(cls: str, up: Collection[str], seconds_left: float | None = None,
          seconds_needed: float = 0.0) -> Decision:  # fmt: skip
    """The place for one request. ``up``: which of ``OWN`` and ``API`` answer now. A request
    with a deadline waits as long as ``seconds_needed`` still fit before it."""
    allowed = ALLOWED.get(cls, frozenset())
    for place in PREFERRED.get(cls, ()):
        if place in allowed and place in up:
            first = place == PREFERRED[cls][0]
            return Decision(place, "first choice" if first else f"{PREFERRED[cls][0]} is down")
    if not allowed:
        return Decision(PERSON, f"no rule for the class {cls!r}")
    if seconds_left is not None and seconds_left > seconds_needed:
        return Decision(WAIT, "nothing allowed answers, and the deadline leaves time")
    return Decision(PERSON, "nothing allowed answers in time")


@dataclass
class Retries:
    """A budget for repeated requests: at most ``share`` of the first attempts, plus ``burst``.

    When a place fails, every caller repeats its request. Three attempts each make three times
    the load of a place that is already failing; a budget caps what is added at ``share``."""

    share: float = 0.1
    burst: float = 10.0
    firsts: int = 0
    repeats: int = 0

    def first(self) -> None:
        self.firsts += 1

    def allow(self) -> bool:
        if self.repeats + 1 > self.burst + self.share * self.firsts:
            return False
        self.repeats += 1
        return True
