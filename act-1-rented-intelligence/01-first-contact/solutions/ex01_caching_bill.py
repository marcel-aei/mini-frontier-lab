"""Solution to exercise 01.1: the monthly bill with and without prompt caching.

2 million requests per day, 3000 input and 300 output tokens each, 2500 of the input tokens are a
shared system prompt. With caching, those 2500 tokens are read from the cache. The cache write
happens about once per cache lifetime and is negligible at this volume.

    uv run python act-1-rented-intelligence/01-first-contact/solutions/ex01_caching_bill.py
"""

from __future__ import annotations

from lab.clients import Usage
from lab.core.cost import AS_OF, cost_usd

REQUESTS_PER_MONTH = 2_000_000 * 30
N_IN, N_OUT, N_SHARED = 3000, 300, 2500
MODELS = ("claude-sonnet-5-5", "gpt-6.2-sol", "gemini-3.8-flash")


def monthly(model: str, cached: bool) -> tuple[float, float]:
    """Monthly cost in USD and the share of it that is output."""
    if cached:
        usage = Usage(N_IN - N_SHARED, N_OUT, cache_read_tokens=N_SHARED)
    else:
        usage = Usage(N_IN, N_OUT)
    total = cost_usd(usage, model) * REQUESTS_PER_MONTH
    output = cost_usd(Usage(0, N_OUT), model) * REQUESTS_PER_MONTH
    return total, output / total


def main() -> None:
    print(f"List prices as of {AS_OF}, {REQUESTS_PER_MONTH:,} requests per month\n")
    print(f"{'model':<20} {'no cache':>12} {'cached':>12} {'saving':>7} {'output share':>13}")
    for model in MODELS:
        plain, _ = monthly(model, cached=False)
        cached, out_share = monthly(model, cached=True)
        print(
            f"{model:<20} {'$' + format(plain, ',.0f'):>12} {'$' + format(cached, ',.0f'):>12} "
            f"{1 - cached / plain:>7.0%} "
            f"{out_share:>13.0%}"
        )
        assert cached < plain
    # The point of the interview question: after caching, output is the larger part of the bill.
    _, share = monthly("claude-sonnet-5-5", cached=True)
    assert share > 0.5
    print(
        "\nMention first: caching roughly halves the bill, and afterwards the 300 output tokens"
        "\nare the biggest cost driver. The next lever is shorter answers, not a shorter prompt."
    )


if __name__ == "__main__":
    main()
