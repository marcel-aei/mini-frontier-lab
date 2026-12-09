"""Solution to exercise 02.3: three places for the current time, and what each costs.

* ``tail``: the time is appended to the new user message and stays there (append-only).
* ``head``: the time, to the second, is the first line of the system prompt.
* ``head-date``: only the date is the first line of the system prompt.

``simulate_cache`` estimates the cached tokens per request under prefix caching, for 20 turns
on one morning. Prices are those of ``claude-sonnet-5-5``; cache writes are left out to keep the
comparison simple.

    uv run python act-1-rented-intelligence/02-the-chat-app/solutions/ex03_coarse_time.py
"""

from __future__ import annotations

import datetime as dt

from lab.chat import PromptLayout, simulate_cache
from lab.chat.app import INSTRUCTIONS
from lab.chat.examples import KNOWLEDGE, LAYOUT_START
from lab.chat.layout import render
from lab.clients import Message
from lab.clients.fake import approx_tokens
from lab.core.cost import PRICES

TURNS = 20
ANSWER = "The handbook answers this in one paragraph, and here is the short version of it. " * 3


def prompts(policy: str) -> list[str]:
    history: list[Message] = []
    out = []
    for t in range(TURNS):
        now = LAYOUT_START + dt.timedelta(seconds=47 * t)
        if policy == "head-date":
            layout = PromptLayout(f"Current date: {now:%Y-%m-%d}\n\n{INSTRUCTIONS}", KNOWLEDGE)
            stamp_time = None
        else:
            layout = PromptLayout(INSTRUCTIONS, KNOWLEDGE, policy)  # type: ignore[arg-type]
            stamp_time = now
        history = history + [Message.user(layout.stamp(f"Question {t + 1}?", stamp_time))]
        out.append(render(layout.system(now=stamp_time), history))
        history = history + [Message.assistant(ANSWER)]
    return out


def main() -> None:
    price = PRICES["claude-sonnet-5-5"]
    print(f"{'policy':<10} {'prompt tok':>10} {'cached':>8} {'share':>6} {'input cost':>11}")
    shares = {}
    for policy in ("tail", "head", "head-date"):
        ps = prompts(policy)
        cached = simulate_cache(ps)
        total = sum(approx_tokens(p) for p in ps)
        cost = ((total - sum(cached)) * price.input + sum(cached) * price.cache_read) / 1e6
        shares[policy] = sum(cached) / total
        print(
            f"{policy:<10} {total:>10,} {sum(cached):>8,} {shares[policy]:>6.0%} {cost * 100:>9.2f} ct"
        )
    print(
        "\nThe time to the second at the top makes every prefix unique. The date alone changes"
        "\nonce a day, so within a day it caches as well as the time at the end of the message."
    )
    assert shares["head"] == 0
    assert shares["head-date"] > 0.85 and shares["tail"] > 0.85


if __name__ == "__main__":
    main()
