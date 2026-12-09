"""Reference solution to the interview exercise of chapter 01: a cached conversation by hand.

The task: a support assistant on claude-sonnet-5-5 has a system prompt of S = 2,000 tokens. A
conversation has K = 10 turns; each user message has u = 100 tokens, each answer a = 300 tokens.
Every request marks two cache breakpoints, after the system prompt and after the last message,
and the turns follow each other within the cache lifetime.

1. How many tokens does request k send, and how many of them are read from the cache, written to
   the cache, or paid at the full input price?
2. What does the whole conversation cost with and without caching?
3. From which turn on is caching cheaper, given that a cache write costs 1.25 times the input?

The answer by hand, in closed form. Request k sends P_k = S + (k-1)(u+a) + u tokens.

* Without caching every token is input: sum of P_k = K(S+u) + (u+a) K(K-1)/2.
* With caching, request 1 writes all of P_1. Request k > 1 reads what request k-1 sent,
  P_{k-1}, and writes the rest, P_k - P_{k-1} = a + u (the previous answer and the new question).
  Reads: (K-1)(S+u) + (u+a)(K-1)(K-2)/2. Writes: (S+u) + (K-1)(u+a).
* Output is K*a in both cases.

The script computes the closed form and checks it against a turn-by-turn sum with
``lab.core.cost.cost_usd``. Prices are those of ``lab.core.cost`` (``AS_OF``); all numbers are
calculations, not measurements.

    uv run python act-1-rented-intelligence/01-first-contact/solutions/interview_cached_conversation_cost.py
"""

from __future__ import annotations

from lab.clients import Usage
from lab.core.cost import AS_OF, cost_usd, price_for

MODEL = "claude-sonnet-5-5"
S, U, A, K = 2000, 100, 300, 10


def prompt(k: int) -> int:
    """Tokens sent by request k (1-based)."""
    return S + (k - 1) * (U + A) + U


def by_hand() -> tuple[float, float]:
    """Cost in USD without and with caching, from the closed form."""
    p = price_for(MODEL)
    sent = K * (S + U) + (U + A) * K * (K - 1) // 2
    reads = (K - 1) * (S + U) + (U + A) * (K - 1) * (K - 2) // 2
    writes = (S + U) + (K - 1) * (U + A)
    assert reads + writes == sent
    output = K * A * p.output
    plain = (sent * p.input + output) / 1e6
    cached = (reads * p.cache_read + writes * p.cache_write + output) / 1e6
    return plain, cached


def turn_by_turn() -> tuple[list[float], list[float]]:
    """Cost per request without and with caching, summed by ``cost_usd``."""
    plain, cached = [], []
    for k in range(1, K + 1):
        plain.append(cost_usd(Usage(prompt(k), A), MODEL))
        read = prompt(k - 1) if k > 1 else 0
        usage = Usage(0, A, cache_read_tokens=read, cache_write_tokens=prompt(k) - read)
        cached.append(cost_usd(usage, MODEL))
    return plain, cached


def main() -> None:
    plain, cached = by_hand()
    plain_turns, cached_turns = turn_by_turn()
    assert abs(plain - sum(plain_turns)) < 1e-12
    assert abs(cached - sum(cached_turns)) < 1e-12

    print(f"Prices as of {AS_OF}, {MODEL}, S={S}, u={U}, a={A}, K={K} (calculation)")
    print(f"  without caching: {100 * plain:.2f} ct")
    print(f"  with caching:    {100 * cached:.2f} ct ({cached / plain:.0%} of it)")

    # Running totals: caching costs more on turn 1 (write surcharge) and pays from turn 2 on.
    running_plain = running_cached = 0.0
    first_cheaper = None
    for k, (p_k, c_k) in enumerate(zip(plain_turns, cached_turns, strict=True), start=1):
        running_plain += p_k
        running_cached += c_k
        if first_cheaper is None and running_cached < running_plain:
            first_cheaper = k
    assert cached_turns[0] > plain_turns[0]
    assert first_cheaper == 2
    print(f"  caching is cheaper in total from turn {first_cheaper} on")
    assert cached < plain


if __name__ == "__main__":
    main()
