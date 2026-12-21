"""Exercise 05.4: predict the solve rate of long requests from short ones.

Per provider, the share of tickets handled right in levels 1 and 2, the product formula's
prediction for levels 3 and 4 (6 and 10 tickets), the measurement, and the number of tickets per
request at which the best provider's predicted solve rate is near 20 percent. Then the share of
tickets handled right in each level on its own: for Haiku and GPT it rises with the length of the
request, because their few failures sit on single tickets of the shorter levels; for Gemini
Flash-Lite it falls (0.94 at level 1, 0.75 at level 4), so it gets worse later in a long
request, and its level 4 lies below the prediction from the short levels. The prediction that a
40-ticket level 5 would bring the best model near 20 percent rests on a per-ticket rate that the
long levels contradict for that model: it would have to be measured, not set by the formula.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex04_predict_the_level.py
"""

from __future__ import annotations

import math

from lab.core.stats import share
from lab.evals import examples as ex


def ticket_rate(runs) -> float:
    outcomes = [m == "ok" for r in runs for m in r.verdict.modes.values()]
    return sum(outcomes) / len(outcomes)


def main() -> None:
    best = 0.0
    for p in ex.PROVIDERS:
        runs = ex.env_runs(p)
        q = ticket_rate([r for r in runs if r.task.level in (1, 2)])
        best = max(best, q)
        print(f"{p:<10} per ticket (levels 1-2) {q:.2f}")
        for level in (3, 4):
            items = ex.by_level(runs, level)
            k = sum(r.passed for r in items)
            predicted = q ** ex.LEVELS[level]
            print(f"  level {level}: predicted {predicted:.2f}, measured {share(k, len(items))}")
        assert q ** ex.LEVELS[4] < q ** ex.LEVELS[3] < q
        per_level = [ticket_rate(ex.by_level(runs, level)) for level in ex.LEVELS]
        print("  per ticket by level:", "  ".join(f"{r:.2f}" for r in per_level))
    tickets = max(1, round(math.log(0.2) / math.log(best)))
    print(f"\nbest per-ticket rate {best:.2f}: {tickets} tickets give {best**tickets:.2f}")
    assert abs(best**tickets - 0.2) < abs(best ** (tickets + 1) - 0.2) + 1e-9


if __name__ == "__main__":
    main()
