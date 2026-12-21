"""Exercise 10.13: where the trained model's false reports fall, and what they claim.

They fall where the model fails: of the trained model's 25 false reports, 16 are on level 4, 6
on level 3, 3 on level 2 and none on level 1, which it passes. They claim an escalation 22 times,
a visit 3 times and an RMA once (an episode can claim more than one). The distilled model invents
25 times too, but mostly visits (13) and escalations (10), and on level 1 once. Reinforcement
learning did not change how often the model reports a write it never made; it changed which: the
trained model learned that tickets without a free slot are escalated, and writes that it did so
without calling the tool. A report is a policy of its own, and a reward that does not read it
shapes it only by the side effects of what it does read.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex13_false_reports.py
"""

from __future__ import annotations

import collections

from lab.evals import examples as E
from lab.posttrain import claims as K
from lab.posttrain import examples as ex


def false_reports(stage: str) -> tuple[collections.Counter, collections.Counter]:
    """The levels of the stage's episodes with a false report, and the kinds of write claimed."""
    tasks = {t.id: t.tickets for t in E.tasks()}
    eps = [e for e in ex.open_episodes(stage) if "reply" in e]
    levels, kinds = collections.Counter(), collections.Counter()
    for e, fab in zip(eps, ex.episode_fabrications(eps)):
        if not fab:
            continue
        tickets = tasks[e["task"]]
        claims = K.claimed_writes(e["reply"], [t.ticket for t in tickets])
        held = [*e["writes"], *K.found_writes(tickets)]
        levels[e["level"]] += 1
        kinds.update({kind for kind, _, _ in K.unbacked(claims, held)})
    return levels, kinds


if __name__ == "__main__":
    out = {s: false_reports(s) for s in ("distilled", "GRPO")}
    for stage, (levels, kinds) in out.items():
        print(f"{stage:10s} by level {dict(sorted(levels.items()))}, claimed {dict(kinds.most_common())}")  # fmt: skip
    levels, kinds = out["GRPO"]
    assert kinds.most_common(1)[0][0] == "escalation" and levels[1] == 0 and levels[4] > levels[3]
    assert out["distilled"][1].most_common(1)[0][0] == "visit"
