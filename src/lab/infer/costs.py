"""What the customer's tokens cost on a rented GPU, by load, against the API's bill (lesson 14.16).

A GPU is paid by the hour and an API by the token. So a GPU's price per token is a curve that
falls with the load, down to the largest load at which it still keeps the objectives, and the
API's is a flat line. ``usd_per_million`` is a point of that curve, ``break_even`` the load at
which it meets the line. Everything here is a calculation from list prices (``lab.core.cost``)
and the peak hour of chapter 13's traffic.
"""

from __future__ import annotations

from dataclasses import dataclass

from lab.core import cost

CARDS = {"h100": cost.H100_X1, "l40s": "gpu-l40s-a/1gpu-8vcpu-32gb"}  # the machines measured


@dataclass(frozen=True)
class Hour:
    """The peak hour at the customer's own load: its reply tokens and the API's bill for it."""

    reply_tokens: int
    api_usd: float  # every class at the API, its prompt cache finding what the engine's finds
    open_usd: float  # chat and tickets alone, the classes that may go to an API, no cache


def peak_hour() -> Hour:
    raise NotImplementedError


def usd_per_hour(card: str) -> float:
    raise NotImplementedError


def usd_per_million(card: str, scale: float, hour: Hour) -> float:
    """USD per million reply tokens, prompts included, of a card that serves ``scale`` times the
    customer's load and is paid for the whole hour."""
    raise NotImplementedError


def break_even(card: str, usd: float) -> float:
    """The multiple of the load from which the card costs less than an API that bills ``usd`` for
    the hour at the customer's own load."""
    raise NotImplementedError


def night_seconds(card: str) -> float:
    """Seconds the card needs for one day's installer batches, at the rate at which it served
    them in its most crowded measured load."""
    raise NotImplementedError
