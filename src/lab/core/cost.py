"""Kosten einer Anfrage, auf den Cent genau.

.. math::

    C = \\frac{n_\\text{in} p_\\text{in} + n_\\text{cw} p_\\text{cw} + n_\\text{cr} p_\\text{cr}
        + n_\\text{out} p_\\text{out}}{10^6}

``n_in`` sind ungecachte Eingabetokens, ``n_cw`` beim Schreiben in den Cache, ``n_cr`` aus dem
Cache gelesen, ``n_out`` Ausgabetokens inklusive Thinking. Preise ``p`` in USD pro Million Tokens.

Die Preistabelle ist ein Schnappschuss (``AS_OF``). Preise ändern sich oft: vor jedem Video die
Quellen in ``SOURCES`` prüfen und die Tabelle aktualisieren.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from lab.clients.base import Usage

AS_OF = "2026-12-09"

SOURCES = {
    "anthropic": "https://platform.claude.com/docs/en/about-claude/pricing",
    "openai": "https://developers.openai.com/api/docs/pricing",
    "gemini": "https://ai.google.dev/gemini-api/docs/pricing",
}


@dataclass(frozen=True)
class Price:
    """USD pro 1 Million Tokens."""

    provider: str
    input: float
    output: float
    cache_read: float
    cache_write: float
    note: str = ""


PRICES: dict[str, Price] = {
    # Anthropic: Cache-Schreiben kostet 1,25x Input (5-Minuten-TTL), Lesen siehe Tabelle.
    "claude-opus-5-5": Price("anthropic", 4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": Price("anthropic", 2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": Price(
        "anthropic", 0.10, 0.50, 0.01, 0.125, note="bis 100K Prompt-Tokens, darüber 0,50/2,50"
    ),
    # OpenAI: Caching automatisch, kein Aufschlag beim Schreiben.
    "gpt-6.2-astra": Price("openai", 8.00, 40.00, 0.40, 8.00, note="bis 272K Input-Tokens"),
    "gpt-6.2-sol": Price("openai", 2.00, 10.00, 0.10, 2.00, note="bis 272K Input-Tokens"),
    "gpt-6-luna": Price("openai", 0.10, 0.50, 0.01, 0.10),
    # Gemini: implizites Caching, kein Aufschlag beim Schreiben (Speicherkosten ignoriert).
    "gemini-4-carbon": Price("gemini", 4.00, 20.00, 0.20, 4.00),
    "gemini-3.8-flash": Price(
        "gemini", 0.75, 3.75, 0.075, 0.75, note="Preis gilt bis 31.12.2026, ab 2027 doppelt"
    ),
    "gemini-3.5-flash-lite": Price("gemini", 0.30, 2.50, 0.03, 0.30),
    # Lokale Modelle und das Fake-LLM kosten nichts außer Strom.
    "fake": Price("fake", 0.0, 0.0, 0.0, 0.0),
    "local": Price("local", 0.0, 0.0, 0.0, 0.0),
}

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "gemini": "gemini-3.5-flash-lite",
}


def price_for(model: str) -> Price:
    if model in PRICES:
        return PRICES[model]
    raise KeyError(f"Kein Preis für {model!r}. Ergänze lab.core.cost.PRICES (Stand {AS_OF}).")


def cost_usd(usage: Usage, model: str) -> float:
    """Kosten einer einzelnen Antwort in USD."""
    p = price_for(model)
    total = (
        usage.input_tokens * p.input
        + usage.cache_write_tokens * p.cache_write
        + usage.cache_read_tokens * p.cache_read
        + usage.output_tokens * p.output
    )
    return total / 1_000_000


def cost_per_million_requests(
    model: str, n_in: int, n_out: int, cached_fraction: float = 0.0
) -> float:
    """Kosten für eine Million gleichartiger Anfragen, praktisch für Back-of-the-Envelope."""
    p = price_for(model)
    n_cached = n_in * cached_fraction
    per_request = ((n_in - n_cached) * p.input + n_cached * p.cache_read + n_out * p.output) / 1e6
    return per_request * 1_000_000
