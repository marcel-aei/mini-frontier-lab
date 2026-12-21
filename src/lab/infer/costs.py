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
    from lab.serve import examples as serving
    from lab.serve import traffic

    api = cost.price_for(cost.DEFAULT_MODELS["anthropic"])
    base = serving.run_summary("qwen-x1")
    prompt, cached, reply = base["prompt_tokens"], base["cached_tokens"], base["decode_tokens"]
    every = (prompt - cached) * api.input + cached * api.cache_read + reply * api.output
    by_class = traffic.tokens(traffic.day(hours=(10, 11)))
    some = sum(by_class[c]["prompt"] * api.input + by_class[c]["reply"] * api.output
               for c in ("chat", "agent"))  # fmt: skip
    return Hour(reply, every / 1e6, some / 1e6)


def usd_per_hour(card: str) -> float:
    return cost.machine_price(CARDS[card])


def usd_per_million(card: str, scale: float, hour: Hour) -> float:
    """USD per million reply tokens, prompts included, of a card that serves ``scale`` times the
    customer's load and is paid for the whole hour."""
    return usd_per_hour(card) / (scale * hour.reply_tokens / 1e6)


def break_even(card: str, usd: float) -> float:
    """The multiple of the load from which the card costs less than an API that bills ``usd`` for
    the hour at the customer's own load."""
    return usd_per_hour(card) / usd


def night_seconds(card: str) -> float:
    """Seconds the card needs for one day's installer batches, at the rate at which it served
    them in its most crowded measured load."""
    from lab.infer import examples as X
    from lab.serve import traffic

    part = {"h100": "load-bf16-256", "l40s": "load-bf16-64"}[card]
    batches = [d for d in X.served(part, card) if d.cls == "batch"]
    rate = sum(d.output for d in batches) / X.gpu(part, card)["wall_seconds"]
    day = traffic.tokens(traffic.day())["batch"]["reply"]
    return day / rate
