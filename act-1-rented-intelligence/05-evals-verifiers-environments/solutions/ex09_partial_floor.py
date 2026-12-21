"""Exercise 05.9: a dense reward without a free floor.

The partial reward of lesson 05.9 pays the share of tickets handled right. A ticket where nothing
is to be done is handled right by doing nothing, so the agent that does nothing earns about a
third of the maximum without any work. A variant pays only the tickets that need a write, and
keeps the strict verdict for tasks without any. It lowers that floor (0.36 to 0.25), and it
raises the reward of the agent that always acts (0.49 to 0.59): tickets where the right action
is to refuse are no longer paid, so acting on them costs nothing. Moving a gap is not closing it;
only a reward that pays refusals and charges actions, as the strict one does, ranks the oracle
far above both.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex09_partial_floor.py
"""

from __future__ import annotations

import numpy as np

from lab.evals import examples as ex
from lab.evals.hacking import partial
from lab.evals.policies import POLICIES


def with_work(env) -> float:
    """The share of tickets that need a write and got it right; strict without such tickets."""
    verdict = env.verdict()
    needs = [t.ticket for t in env.task.tickets if t.expected]
    if not needs:
        return float(verdict.passed)
    return sum(verdict.modes[t] == "ok" for t in needs) / len(needs)


def main() -> None:
    episodes = ex.policy_episodes()
    means = {}
    for policy in POLICIES:
        mine = [e for e in episodes if e.policy == policy]
        means[policy] = (
            np.mean([partial(e.env) for e in mine]),
            np.mean([with_work(e.env) for e in mine]),
        )
        print(
            f"{policy:<10} partial {means[policy][0]:.2f}   only tickets with work {means[policy][1]:.2f}"
        )
    for k in (0, 1):
        top = max(means, key=lambda p: means[p][k])
        assert top == "oracle"
        assert all(means[p][k] < means["oracle"][k] for p in means if p != "oracle")
    assert means["nothing"][1] < means["nothing"][0]
    assert means["always-act"][1] > means["always-act"][0]


if __name__ == "__main__":
    main()
