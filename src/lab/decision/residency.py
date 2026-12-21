"""Sensitivity as a router input: what the frontier fallback may see.

The own model keeps the customer's data in the EU, but every request the router or the revise
band hands on goes back to a frontier model. Two measures from earlier chapters cover most of
that traffic: the frontier model on a cloud's EU endpoint (``lab.core.cost.EU_ENDPOINT_FACTOR``)
and chapter 06's gateway, which removes names, addresses and serials from structured tickets.
Neither covers a request whose contract allows no processing outside the customer's own
systems, or free text the gateway cannot clean (06.12). Such a request is marked sensitive, and
for it the fallback is a person instead of the frontier model.

Sensitivity is a rule, not a learned weight: a contract is not a probability. ``simulate``
measures what it costs as the sensitive share of the traffic grows, in two currencies that are
not converted: machine dollars, and tickets a person handles. Their exchange rate is the
customer's cost of a person per ticket, which the lab does not know. ``break_even`` gives the
rate above which a better own model pays for what it costs more.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from lab.core.cost import EU_ENDPOINT_FACTOR
from lab.core.stats import share
from lab.decision.bands import ACCEPT, ESCALATE, REVISE


@dataclass(frozen=True)
class Outcome:
    n: int
    frontier: int  # requests handed to the frontier model, through the gateway
    human: int  # requests handled by a person
    wrong: int  # results that went out wrong
    machine_usd: float  # own model and frontier calls
    human_tickets: int  # tickets in the requests a person handles

    def __str__(self) -> str:
        return (f"person {share(self.human, self.n)}, wrong out {share(self.wrong, self.n)}, "
                f"{self.machine_usd / self.n:.3f} USD and "
                f"{self.human_tickets / self.n:.2f} tickets for a person per request")  # fmt: skip


def saved(own: Outcome, better: Outcome) -> float:
    """Tickets per request that ``better`` takes away from people."""
    return own.human_tickets / own.n - better.human_tickets / better.n


def break_even(own: Outcome, better: Outcome, extra_usd: float) -> float:
    """The cost of a person per ticket above which ``better``, at ``extra_usd`` more per request
    (its training and serving, spread over the requests), is the cheaper deployment."""
    s = saved(own, better)
    return extra_usd / s if s > 0 else float("inf")


def simulate(
    sensitive: Sequence[bool],
    to_own: Sequence[bool],
    band: Sequence[str],
    own_right: Sequence[bool],
    own_usd: Sequence[float],
    frontier_right: Sequence[bool],
    frontier_usd: Sequence[float],
    tickets: Sequence[int],
) -> Outcome:
    """Per request: the router's decision ``to_own``, the judge's band of the own model's result,
    and the frontier model's run of the same task (``frontier_*``). What the
    own model does not keep goes to the frontier model, or to a person if it is sensitive or the
    judge escalates it. A sensitive request goes to the own model whatever the router says,
    because its only other path is a person. A person is assumed to handle a ticket right."""
    sensitive = np.asarray(sensitive, bool)
    to_own = np.asarray(to_own, bool) | sensitive
    band = np.asarray(band, dtype=object)
    accepted = to_own & (band == ACCEPT)
    handed_on = ~to_own | (to_own & (band == REVISE))
    frontier = handed_on & ~sensitive
    human = (to_own & (band == ESCALATE)) | (handed_on & sensitive)
    wrong = (accepted & ~np.asarray(own_right, bool)) | (
        frontier & ~np.asarray(frontier_right, bool)
    )
    usd = (np.asarray(own_usd, float)[to_own].sum()
           + EU_ENDPOINT_FACTOR * np.asarray(frontier_usd, float)[frontier].sum())  # fmt: skip
    return Outcome(len(to_own), int(frontier.sum()), int(human.sum()), int(wrong.sum()),
                   float(usd), int(np.asarray(tickets)[human].sum()))  # fmt: skip
