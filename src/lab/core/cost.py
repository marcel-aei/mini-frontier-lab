"""The cost of a request, to the cent.

.. math::

    C = \\frac{n_\\text{in} p_\\text{in} + n_\\text{cw} p_\\text{cw} + n_\\text{cr} p_\\text{cr}
        + n_\\text{out} p_\\text{out}}{10^6}

``n_in`` are uncached input tokens, ``n_cw`` tokens written to the cache, ``n_cr`` tokens read
from the cache, ``n_out`` output tokens including thinking. Prices ``p`` in USD per million tokens.

The price table is a snapshot (``AS_OF``). Prices change often: before publishing a lesson, check the
sources in ``SOURCES`` and update the table.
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
    """USD per 1 million tokens."""

    provider: str
    input: float
    output: float
    cache_read: float
    cache_write: float
    note: str = ""


PRICES: dict[str, Price] = {
    # Anthropic: cache writes cost 1.25x input (5-minute TTL), reads see table.
    "claude-opus-5-5": Price("anthropic", 4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": Price("anthropic", 2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": Price(
        "anthropic", 0.10, 0.50, 0.01, 0.125, note="up to 100K prompt tokens, 0.50/2.50 above"
    ),
    # OpenAI: automatic caching. From GPT-5.6 on, writes cost 1.25x input with the default
    # 30-minute lifetime (2.5x for 12 hours): developers.openai.com/api/docs/guides/prompt-caching
    "gpt-6.2-astra": Price("openai", 8.00, 40.00, 0.40, 10.00, note="up to 272K input tokens"),
    "gpt-6.2-sol": Price("openai", 2.00, 10.00, 0.10, 2.50, note="up to 272K input tokens"),
    "gpt-6-luna": Price("openai", 0.10, 0.50, 0.01, 0.125),
    # Gemini: implicit caching, no surcharge for writes (storage cost ignored).
    "gemini-4-carbon": Price("gemini", 4.00, 20.00, 0.20, 4.00),
    "gemini-3.8-flash": Price(
        "gemini", 0.75, 3.75, 0.075, 0.75, note="price valid until 2026-12-31, doubles from 2027"
    ),
    "gemini-3.5-flash-lite": Price("gemini", 0.30, 2.50, 0.03, 0.30),
    # Embedding models bill input tokens only.
    "text-embedding-3-small": Price("openai", 0.02, 0.0, 0.0, 0.02, note="embeddings, no cache"),
    "gemini-embedding-001": Price("gemini", 0.15, 0.0, 0.0, 0.15, note="embeddings, no cache"),
    # Local models and the fake LLM cost nothing but electricity.
    "fake": Price("fake", 0.0, 0.0, 0.0, 0.0),
    "local": Price("local", 0.0, 0.0, 0.0, 0.0),
}

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "gemini": "gemini-3.5-flash-lite",
}


# --- the frontier model on an EU endpoint (chapter 11) ------------------------------------------
# The provider's own API offers no EU location (Anthropic: inference_geo "global" or "us"); the
# cloud platforms do, at a premium on every token price over their global endpoints.
EU_ENDPOINT_AS_OF = "2026-12-18"
EU_ENDPOINT_SOURCES = (
    "https://platform.claude.com/docs/en/build-with-claude/data-residency",
    "https://platform.claude.com/docs/en/api/claude-on-vertex-ai",  # multi-region "eu", +10 %
)
EU_ENDPOINT_FACTOR = 1.1


def price_for(model: str) -> Price:
    if model in PRICES:
        return PRICES[model]
    raise KeyError(f"No price for {model!r}. Add it to lab.core.cost.PRICES (as of {AS_OF}).")


def cost_usd(usage: Usage, model: str) -> float:
    """Cost of a single response in USD."""
    raise NotImplementedError("cost of one response from its usage and the price table")


def cost_per_million_requests(
    model: str, n_in: int, n_out: int, cached_fraction: float = 0.0
) -> float:
    """Cost of one million identical requests, handy for back-of-the-envelope math."""
    raise NotImplementedError("cost of one million identical requests")
