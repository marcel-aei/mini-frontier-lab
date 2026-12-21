"""Exercise 14.13: how many prompt tokens per second a card can read with a given budget.

At the limit every step reads, u = 1, so the rate is (C - B) / t_C. With 80 decoding sequences a
budget of 512 lets the H100 read 32,000 tokens per second and the L40S 20,000. With
8,192 it is about 280,000 against 100,000. The small budget hides the difference between the cards,
because the floor of a step is mostly launches; the large one shows it, because then the L40S has
to compute, and it has less arithmetic (a calculation from steps on an idle engine).
"""

from __future__ import annotations

from lab.infer import examples as X

DECODING = 80


def limit(card: str, budget: int) -> float:
    """Prompt tokens per second if every step reads a full budget."""
    times = X.prefills("bf16", card)
    seconds = times[256] if budget <= 512 else times[budget]
    return (budget - DECODING) / seconds


if __name__ == "__main__":
    for budget in (512, 8192):
        h100, l40s = limit("h100", budget), limit("l40s", budget)
        print(f"budget {budget:5,}: H100 {h100:9,.0f} tokens per second, L40S {l40s:9,.0f}, "
              f"ratio {h100 / l40s:.1f}")  # fmt: skip
    assert limit("h100", 8192) / limit("l40s", 8192) > limit("h100", 512) / limit("l40s", 512)
