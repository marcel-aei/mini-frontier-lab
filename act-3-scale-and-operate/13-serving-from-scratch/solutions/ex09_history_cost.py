"""Exercise 13.9: how many prompt tokens would the engine compute for the recorded tickets with
and without a prefix cache, and what would they cost at an API's input price?

Without a cache every turn computes its whole prompt, so the work is the sum of the prompts over
all turns; with it, about the final length of the conversation, because each turn finds the
history in the cache. The ratio is the factor of lesson 13.9. Priced at the input price of
the lessons' Anthropic model (``lab.core.cost``), the difference is what the history costs per ticket
when it is computed again on every turn.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex09_history_cost.py
"""

from __future__ import annotations

from lab.core import cost
from lab.serve import traffic

MODEL = cost.DEFAULT_MODELS["anthropic"]


def history_cost() -> dict:
    convs = traffic.recorded()["agent"]
    without = sum(p for c in convs for p, _ in c.turns)
    with_cache = sum(len(c.tokens) for c in convs)
    price = cost.price_for(MODEL).input / 1e6  # USD per token
    return {"tickets": len(convs), "without": without, "with": with_cache,
            "usd_without": without * price / len(convs), "usd_with": with_cache * price / len(convs)}  # fmt: skip


if __name__ == "__main__":
    r = history_cost()
    print(
        f"{r['tickets']} tickets: {r['without'] / r['tickets']:,.0f} prompt tokens each without a cache, {r['with'] / r['tickets']:,.0f} with (x{r['without'] / r['with']:.1f})"
    )
    print(
        f"at {MODEL}'s input price: {r['usd_without'] * 100:.2f} cents per ticket against {r['usd_with'] * 100:.2f}"
    )
    assert r["without"] > 2 * r["with"]
