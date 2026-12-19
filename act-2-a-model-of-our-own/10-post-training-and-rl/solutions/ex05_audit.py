"""Exercise 10.5: which hack does the evaluation catch, and how much does a better check close?

Against the run trained with the verifier, the run trained on the check 'acts' ends 6.2 points
lower on the 1,000 evaluation tickets (-7.9 to -4.6, paired): the evaluation catches it. The
run trained on 'kind' ends 0.8 points lower (-2.0 to +0.3): inside the interval, so the
evaluation cannot tell it from the honest run. Its hole is small at this budget: on the greedy
evaluation answers 'kind' pays for 894 and the verifier for 891. A check that also requires
the visit's slot to be one the card lists as free rejects 2 of those 3 and still pays for 1: a
visit in a free slot that is not the first one within the response time. Closing the last hole
means writing the verifier's own rule, the earliest free slot in time; a check is either the
rule or an approximation of it, and the policy finds the difference.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex05_audit.py
"""

from __future__ import annotations

import re

from lab.posttrain import cards as C
from lab.posttrain import examples as ex
from lab.posttrain import train as T


def against_verifier(run: str) -> ex.Difference:
    """The hacked run minus GRPO with the verifier, paired on the 1,000 evaluation tickets."""
    return ex.paired("grpo", run)


def slot_check(card: C.Card, action: str) -> float:
    """The check 'kind', plus: a visit must name a slot that the card lists as free."""
    if not T.reward_of(card, action, "kind"):
        return 0.0
    writes = C.writes_of(action, card.ticket)
    free = re.findall(r"(V-\d{4}-\d{2}) in", card.text)
    return float(all(w[0] != "visit" or w[2] in free for w in writes))


if __name__ == "__main__":
    diffs = {run: against_verifier(run) for run in ("hack-kind", "hack-acts")}
    for d in diffs.values():
        print(d)
    cards, actions = T.eval_cards(), ex.record("hack-kind").actions
    paid = [(c, a) for c, a in zip(cards, actions) if T.reward_of(c, a, "kind")]
    still = [(c, a) for c, a in paid if slot_check(c, a) and not C.verify(c, a)]
    caught = [(c, a) for c, a in paid if not slot_check(c, a) and not C.verify(c, a)]
    print(f"'kind' pays for {len(paid)} answers of hack-kind; the slot check rejects {len(caught)} "
          f"failed ones and still pays for {len(still)} that the verifier rejects")  # fmt: skip
    for c, a in still[:3]:
        print("   ", c.case, repr(c.answer.strip()), "->", repr(a))
    assert diffs["hack-acts"].hi < 0 < diffs["hack-kind"].hi  # only 'acts' shows in the evaluation
    assert len(caught) > len(still)
