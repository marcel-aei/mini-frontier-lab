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
        raise NotImplementedError


def saved(own: Outcome, better: Outcome) -> float:
    """Tickets per request that ``better`` takes away from people."""
    raise NotImplementedError


def break_even(own: Outcome, better: Outcome, extra_usd: float) -> float:
    """The cost of a person per ticket above which ``better``, at ``extra_usd`` more per request
    (its training and serving, spread over the requests), is the cheaper deployment."""
    raise NotImplementedError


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
    raise NotImplementedError
