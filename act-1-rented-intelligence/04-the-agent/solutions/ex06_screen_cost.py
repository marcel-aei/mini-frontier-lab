"""Solution to exercise 04.6: how the cost of a computer-use task grows with its screens.

The prompt of request j of a portal run is about a + b j tokens: a fixed part (system prompt,
tools, task) and b tokens of history per step (the action and the screen it returned). A task of
m requests reads

    sum over j = 1..m of (a + b j) = m a + b m (m + 1) / 2

tokens: linear in m for the fixed part, quadratic for the history. a and b are fitted to the
recorded portal runs of each provider with least squares; the totals for 10 and 30 requests are
calculations, priced with ``lab.core.cost``. Two ways to halve the history: a screen half as long
(b halves), or a context that keeps only the last screen (the history stops growing).

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex06_screen_cost.py
"""

from __future__ import annotations

import numpy as np

from lab.agent import examples as ex
from lab.core.cost import DEFAULT_MODELS, price_for


def tokens(a: float, b: float, m: int) -> float:
    return m * a + b * m * (m + 1) / 2


def main() -> None:
    for provider in ex.PROVIDERS:
        points = [(j + 1, r.usage.prompt_tokens) for run in ex.screen_runs(provider)
                  for j, r in enumerate(run.responses)]  # fmt: skip
        x, y = np.array(points, dtype=float).T
        b, a = np.polyfit(x, y, 1)
        price = price_for(DEFAULT_MODELS[provider]).input / 1e6 * 100  # ct per token
        ten, thirty = tokens(a, b, 10), tokens(a, b, 30)
        last_only = 30 * (a + b)  # every request carries the fixed part and one screen
        print(
            f"{provider:<10}a = {a:6.0f}, b = {b:5.0f} tokens per step (fit, {len(points)} requests)"
        )
        print(
            f"  10 requests {ten:>9,.0f} tokens {ten * price:.3f} ct | 30 requests {thirty:>9,.0f} "
            f"tokens {thirty * price:.3f} ct ({thirty / ten:.1f} times)"
        )
        print(
            f"  30 requests, screens half as long {tokens(a, b / 2, 30):>9,.0f} tokens; "
            f"only the last screen {last_only:>9,.0f} tokens"
        )
        assert b > 0 and thirty > 3 * ten  # more than linear: the history is resent every step


if __name__ == "__main__":
    main()
