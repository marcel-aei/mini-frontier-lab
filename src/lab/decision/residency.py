"""Where a request may go: data residency as a constraint on the router and the judge.

The customer took an own model to keep its data in the EU (chapter 06). The router and the
judge's revise band send part of the traffic back to a frontier model, and every such request
leaves the customer's systems again. That is the tension, and it has no single answer, because
"in the EU" means different things to different contracts. Four levels, each stricter than the
one before:

| Level | Where a request the own model does not take goes | What still leaves |
|---|---|---|
| ``anywhere`` | the frontier provider's API, inference in any region | everything |
| ``EU region`` | the same model on a cloud's EU endpoint, at a premium | everything, to EU machines of a US provider |
| ``EU, pseudonyms`` | the EU endpoint, through the gateway of chapter 06 | text without names, addresses, serials |
| ``nothing leaves`` | a person of the customer's second-level support | nothing |

Three things decide which level a customer can live with. The EU endpoint keeps the bytes in
the EU, but the provider is still a US company, which some contracts exclude. The gateway
removes personal data reliably from structured tickets, but not from free text (chapter 06:
13 percent of the installer batches still leaked with the best detector), so on a free-text
channel the pseudonym level sends nothing out and collapses into ``nothing leaves``. And for the
customer who holds the key, pseudonymized data remain personal data; the level is only a
resolution where the contract counts pseudonyms as leaving no personal data.

What does not change with the level is the decision model itself: router and judge read typed
features and run next to the own model, so they never send anything out. An LLM judge would:
at the two strictest levels it is not an option.

``simulate`` runs one level on recorded episodes: the router sends each request to the own
model or not, the judge sorts the own model's results into bands, and whatever the own model
does not keep goes where the level allows. The outcome is three numbers per level: the share
handled by a person, the share that goes out wrong, and the cost. A person is assumed to handle
a ticket right, at ``lab.core.cost.HUMAN_USD_PER_TICKET``; both are assumptions, not
measurements, and the curve is shown for more than one price of a person's work.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lab.core.cost import HUMAN_USD_PER_TICKET, REGION_FACTOR
from lab.core.stats import share
from lab.decision.bands import ACCEPT, ESCALATE, REVISE


@dataclass(frozen=True)
class Level:
    name: str
    frontier: bool  # may a request go to a frontier model at all
    region: str  # where its inference runs, a key of REGION_FACTOR
    pseudonyms: bool  # only what the gateway leaves of the request goes out


LEVELS = (
    Level("anywhere", True, "global", False),
    Level("EU region", True, "eu", False),
    Level("EU, pseudonyms", True, "eu", True),
    Level("nothing leaves", False, "eu", True),
)
CHANNELS = ("tickets", "free text")  # free text: the gateway cannot clean it reliably (06.6)


def frontier_allowed(level: Level, channel: str) -> bool:
    if channel not in CHANNELS:
        raise ValueError(f"unknown channel {channel!r}, allowed: {CHANNELS}")
    return level.frontier and not (level.pseudonyms and channel == "free text")


@dataclass(frozen=True)
class Outcome:
    level: str
    n: int
    own: int  # results of the own model that went out (accepted)
    frontier: int
    human: int
    wrong: int  # results that went out wrong
    usd: float  # total: own model, frontier calls, people

    def __str__(self) -> str:
        return (f"{self.level:15s} own {self.own:3d}, frontier {self.frontier:3d}, "
                f"person {share(self.human, self.n)}, wrong out {share(self.wrong, self.n)}, "
                f"{self.usd / self.n:.4f} USD per request")  # fmt: skip


def simulate(
    level: Level,
    channel: str,
    to_own: Sequence[bool],
    band: Sequence[str],
    own_right: Sequence[bool],
    own_usd: Sequence[float],
    frontier_right: Sequence[bool],
    frontier_usd: Sequence[float],
    masked_right: Sequence[bool],
    masked_usd: Sequence[float],
    tickets: Sequence[int],
    human_usd_per_ticket: float = HUMAN_USD_PER_TICKET,
) -> Outcome:
    """One level on paired records: per request, the own model's run (``own_*``), the frontier
    model's run of the same task and trial plainly (``frontier_*``) and through the gateway
    (``masked_*``). ``to_own`` is the router's decision, ``band`` the judge's band of the own
    model's result (ignored where the router did not send the request to the own model)."""
    to_own, band = np.asarray(to_own, bool), np.asarray(band, dtype=object)
    own_right = np.asarray(own_right, bool)
    accepted = to_own & (band == ACCEPT)
    handed_on = (~to_own) | (to_own & (band == REVISE))
    escalated = to_own & (band == ESCALATE)
    if frontier_allowed(level, channel):
        right = np.asarray(masked_right if level.pseudonyms else frontier_right, bool)
        cost = np.asarray(masked_usd if level.pseudonyms else frontier_usd, float)
        frontier = handed_on
        human = escalated
    else:
        right, cost = np.ones(len(to_own), bool), np.zeros(len(to_own))
        frontier = np.zeros(len(to_own), bool)
        human = escalated | handed_on
    wrong = (accepted & ~own_right) | (frontier & ~right)
    usd = (np.asarray(own_usd, float)[to_own].sum()
           + REGION_FACTOR[level.region] * cost[frontier].sum()
           + human_usd_per_ticket * np.asarray(tickets, float)[human].sum())  # fmt: skip
    return Outcome(level.name, len(to_own), int(accepted.sum()), int(frontier.sum()),
                   int(human.sum()), int(wrong.sum()), float(usd))  # fmt: skip
