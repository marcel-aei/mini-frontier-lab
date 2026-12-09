"""Solution to exercise 02.4: which facts get lost, by kind and by position.

The recorded context-rot runs (``data/fixtures/02/rot-*.json``) hold 20 conversations per
provider with 6 facts each. Here the facts are split two ways: facts that changed during the
conversation against facts stated once, and facts whose latest statement sits in the first
half of the conversation against the second half.

    uv run python act-1-rented-intelligence/02-the-chat-app/solutions/ex04_recall_by_position.py
"""

from __future__ import annotations

from collections import defaultdict

from lab.chat import examples as ex
from lab.core.stats import wilson


def split(provider: str) -> dict[str, list[bool]]:
    groups: dict[str, list[bool]] = defaultdict(list)
    for item in ex.run_rot(ex.chat_client(provider, f"rot-{provider}")):
        n_turns = len(item.conversation.turns)
        for fact, ok in zip(item.conversation.facts, item.correct, strict=True):
            groups["changed" if fact.updated else "stated once"].append(ok)
            groups["first half" if fact.turn < n_turns / 2 else "second half"].append(ok)
            groups["all"].append(ok)
    return groups


def main() -> None:
    columns = ["all", "stated once", "changed", "first half", "second half"]
    print(f"{'provider':<10}" + "".join(f"{c:>13}" for c in columns))
    for provider in ex.PROVIDERS:
        g = split(provider)
        row = "".join(f"{sum(g[c]) / len(g[c]):>12.0%} " for c in columns)
        print(f"{provider:<10}{row}")
        assert len(g["changed"]) + len(g["stated once"]) == len(g["all"])
        assert len(g["first half"]) + len(g["second half"]) == len(g["all"])
        assert len(g["all"]) == len(ex.ROT_LENGTHS) * ex.ROT_N * ex.ROT_FACTS
    print("n" + " " * 9 + "".join(f"{len(g[c]):>12} " for c in columns))
    print("\nCounts per group: same for every provider, because the conversations are seeded.")
    # Neither split explains the errors at this n: the 95% intervals of each pair overlap.
    for provider in ex.PROVIDERS:
        g = split(provider)
        for a, b in [("stated once", "changed"), ("first half", "second half")]:
            (lo_a, hi_a), (lo_b, hi_b) = (wilson(sum(g[c]), len(g[c])) for c in (a, b))
            assert lo_a <= hi_b and lo_b <= hi_a, (provider, a, b)
    print("With so few wrong answers no split stands out: the 95% intervals of each pair overlap.")


if __name__ == "__main__":
    main()
