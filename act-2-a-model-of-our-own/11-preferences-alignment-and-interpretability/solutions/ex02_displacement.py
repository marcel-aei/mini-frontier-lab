"""Exercise 11.2: what does plain DPO answer where it gives no action, and what did the
distilled model answer there?

On 78 of the 128 tickets where plain DPO writes no valid action, the distilled model it started
from was right; on 44 it made a wrong write, on 6 it missed one. The invalid answers begin with
an action word and continue as web text ("escalate in the United States of the United States",
"rma note"): the loss pushed down the rejected answers, the chosen ones fell with them, and the
freed probability went to continuations that chapter 09's pretraining had made likely. The
failure is not on hard tickets; it is everywhere the format was held only by the probability
the loss took away.

    uv run python act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/solutions/ex02_displacement.py
"""

from __future__ import annotations

import collections

from lab.align import examples as X
from lab.posttrain import cards as C
from lab.posttrain import train as T


def displaced(run: str = "dpo", start: str = "sft-anthropic"):
    """The tickets where ``run`` answers invalidly: what ``start`` did there, and the answers."""
    cards = T.eval_cards()
    after, before = X.record(run).actions, X.record(start).actions
    idx = [i for i, (c, a) in enumerate(zip(cards, after)) if C.outcome(c, a) == "invalid"]
    was = collections.Counter(C.outcome(cards[i], before[i]) for i in idx)
    return was, collections.Counter(after[i] for i in idx)


if __name__ == "__main__":
    was, answers = displaced()
    print("the distilled model on those tickets:", dict(was))
    for text, n in answers.most_common(6):
        print(f"  {n:2d}x {text!r}")
    assert sum(was.values()) == 128 and was["right"] > sum(was.values()) / 2
