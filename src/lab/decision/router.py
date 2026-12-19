"""Routing on a probability: what each threshold buys and costs.

The router predicts, before the work, the probability ``p`` that the own model gets a request
right. Requests with ``p`` below a threshold go to the frontier API, the rest to the own model.
Raising the threshold moves requests to the API: success goes up toward the API's, and so does
the bill. ``curve`` measures that trade on recorded episodes: for every request both sides were
run, so the outcome of either choice is known, not estimated.

Two reference points frame the curve. ``never`` sends everything to the own model, ``always``
everything to the API. A router earns its place if some threshold reaches a success close to
``always`` at a cost close to ``never``; ``oracle`` (send exactly the requests the own model
fails) is the bound no router can beat.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Point:
    threshold: float
    success: int  # requests handled right
    to_api: int  # requests sent to the API
    n: int
    usd: float  # total cost of the requests


def at(
    p: Sequence[float],
    own_right: Sequence[bool],
    api_right: Sequence[bool],
    own_usd: Sequence[float],
    api_usd: Sequence[float],
    threshold: float,
) -> Point:
    p = np.asarray(p, float)
    to_api = p < threshold
    right = np.where(to_api, np.asarray(api_right, bool), np.asarray(own_right, bool))
    usd = np.where(to_api, np.asarray(api_usd, float), np.asarray(own_usd, float))
    return Point(threshold, int(right.sum()), int(to_api.sum()), len(p), float(usd.sum()))


def curve(p, own_right, api_right, own_usd, api_usd, thresholds=None) -> list[Point]:
    """``at`` for every threshold, from everything to the own model (0) to everything to the API
    (above 1)."""
    if thresholds is None:
        thresholds = [*np.round(np.linspace(0, 1, 21), 2), 1.01]
    return [at(p, own_right, api_right, own_usd, api_usd, float(t)) for t in thresholds]


def oracle(own_right, api_right, own_usd, api_usd) -> Point:
    """Send exactly the requests the own model gets wrong: the bound on any router."""
    p = np.asarray(own_right, float)  # 1 where the own model is right, 0 where it is wrong
    return at(p, own_right, api_right, own_usd, api_usd, 0.5)


def break_even(p, api_usd, threshold: float) -> float:
    """The cost per episode below which the own model makes the router cheaper than the API
    alone: what the API would have cost on exactly the requests routed to the own model."""
    sent = np.asarray(p, float) >= threshold
    return float(np.asarray(api_usd, float)[sent].mean()) if sent.any() else float("nan")
