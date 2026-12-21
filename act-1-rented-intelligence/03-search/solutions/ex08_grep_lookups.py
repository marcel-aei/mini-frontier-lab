"""Solution to exercise 03.8: where grep spends its lookups.

Every recorded run of the agent without an index is read again: how many greps and reads it
made per kind of question, how many runs used all six requests of the loop, and whether a long
run goes with a wrong answer. Two-hop questions count as their own kind. No new API call.

    uv run python act-1-rented-intelligence/03-search/solutions/ex08_grep_lookups.py
"""

from __future__ import annotations

from collections import defaultdict

from lab.core.stats import share
from lab.search import examples as ex

LIMIT = 6  # requests per question in lab.search.tool.answer_agent


def main() -> None:
    long_wrong = long_total = short_wrong = short_total = 0
    for p in ex.PROVIDERS:
        runs = ex.run_answers(ex.answer_client(p, "grep"), "grep")
        lookups: dict[str, list[int]] = defaultdict(list)
        at_limit = 0
        for a in runs:
            kind = "two-hop" if a.question.hops == 2 else a.question.kind
            lookups[kind].append(len(a.searches))
            full = len(a.responses) >= LIMIT
            at_limit += full
            if full:
                long_total += 1
                long_wrong += not a.correct
            else:
                short_total += 1
                short_wrong += not a.correct
        cells = "  ".join(f"{k} {sum(v) / len(v):.1f}" for k, v in lookups.items())
        print(f"{p:<10} lookups per question: {cells}   runs at the limit: {at_limit}/{len(runs)}")
    print(f"wrong answers in runs at the limit:  {share(long_wrong, long_total)}")
    print(f"wrong answers in the other runs:     {share(short_wrong, short_total)}")
    assert long_total and short_total
    assert long_wrong / long_total > short_wrong / short_total


if __name__ == "__main__":
    main()
