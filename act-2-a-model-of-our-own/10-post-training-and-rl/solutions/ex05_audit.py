"""Exercise 10.5: when does the evaluation catch a hack, and how much does a better check close?

RESULT

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex05_audit.py
"""

from __future__ import annotations

import re

from lab.posttrain import cards as C
from lab.posttrain import examples as ex
from lab.posttrain import train as T


def first_below(run: str, start: str = "sft-anthropic") -> int | None:
    """The first evaluation step at which ``run`` is worse than the distilled model."""
    base = ex.record(start).k / ex.record(start).n
    return next((s for s, v in zip(*ex.curve(run)) if s > 0 and v < base), None)


def slot_check(card: C.Card, action: str) -> float:
    """The check 'kind', plus: a visit must name a slot that the card lists as free."""
    if not T.reward_of(card, action, "kind"):
        return 0.0
    writes = C.writes_of(action, card.ticket)
    free = re.findall(r"(V-\d{4}-\d{2}) in", card.text)
    return float(all(w[0] != "visit" or w[2] in free for w in writes))


if __name__ == "__main__":
    for run in ("hack-kind", "hack-acts"):
        print(f"{run}: first evaluation below the distilled model at step {first_below(run)}")
    cards, actions = T.eval_cards(), ex.record("hack-kind").actions
    paid = [(c, a) for c, a in zip(cards, actions) if T.reward_of(c, a, "kind")]
    still = [(c, a) for c, a in paid if slot_check(c, a) and not C.verify(c, a)]
    caught = [(c, a) for c, a in paid if not slot_check(c, a) and not C.verify(c, a)]
    print(f"'kind' pays for {len(paid)} answers of hack-kind; the slot check rejects {len(caught)} "
          f"failed ones and still pays for {len(still)} that the verifier rejects")  # fmt: skip
    for c, a in still[:3]:
        print("   ", c.case, repr(c.answer.strip()), "->", repr(a))
