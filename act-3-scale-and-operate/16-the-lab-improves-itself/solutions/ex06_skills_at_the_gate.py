"""Exercise 16.6: six skills at the gate.

In the order in which they were written, one skill passes: the one about damaged units, as the fourth
attempt. Had it come fifth or later, the same results would have been refused, because every attempt
leaves less of the allowed error for the next one. So put the best candidate first. The order must
come from something else than the gate's own batches, for example from the results of a search.
A skill that is refused is not proven useless; the evidence was too thin for this attempt.
"""

from __future__ import annotations

from lab.improve import examples as I
from lab.improve.gate import Gate


def through(names: list[str]) -> Gate:
    gate, before = Gate(), I.solved("check-record")
    for n in names:
        gate.ask(n, I.solved(f"check-{n}"), before)
    return gate


if __name__ == "__main__":
    names = [v["name"] for v in I.gpu("search-log")["skills"]["variants"][:-1]]
    for x in through(names).log:
        print(f"{x['attempt']}. {x['candidate']:30s} {100 * x['gain']:+5.1f} points, score {x['score']:+.2f}, "
              f"needed {x['needed']:.2f}: {'passes' if x['passed'] else 'refused'}")  # fmt: skip
    best = "skill-damage-exception-first"
    others = [n for n in names if n != best]
    places = []
    for place in range(len(names)):
        order = [*others[:place], best, *others[place:]]
        passed = [x["candidate"] for x in through(order).log if x["passed"]]
        places.append(best in passed)
    print("the best skill passes as attempt number", [i + 1 for i, ok in enumerate(places) if ok])
    assert [x["candidate"] for x in through(names).log if x["passed"]] == [best]
    assert places == [True] * 4 + [False] * 2
