"""Solution to exercise 04.15: does a quorum of three votes err as independent votes would?

For every provider and context of the recorded triage runs (24 tasks, three trials each), the
error of a single vote ``eps_1`` is the share of the 72 votes that are wrong. If the three votes
on a task erred independently, a quorum would be wrong with probability

    eps_3 = 3 eps_1^2 (1 - eps_1) + eps_1^3

and on 24 tasks the expected number of wrong quorums is 24 eps_3. The measured number comes from
the votes themselves (``multi.vote``; a quorum without a majority counts as not right).

In the recorded runs the measured number is above the prediction in all six contexts with more
than two wrong votes (every workflow in the prompt: 2, 5 and 6 wrong quorums against 0.6, 2.4 and
4.1 expected). Each count is small, but all point the same way, and the errors sit on few tasks: with every workflow in the prompt on 4, 5 and 7 of 24. A task that
fails once tends to fail every time, so the quorum fails on it too. A vote lowers the error only
on tasks where the votes disagree, and on these tasks they rarely do.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex15_quorum_independence.py
"""

from __future__ import annotations

from collections import defaultdict

from lab.agent import examples as ex
from lab.agent import multi


def eps_3(eps_1: float) -> float:
    """Error of a majority of three independent votes, each wrong with probability ``eps_1``."""
    return 3 * eps_1**2 * (1 - eps_1) + eps_1**3


def main() -> None:
    assert abs(eps_3(0.1) - 0.028) < 1e-12
    print(
        f"{'':<10}{'context':<8}{'eps_1':>7}{'expected':>10}{'measured':>10}{'tasks with an error':>21}"
    )
    for p in ex.PROVIDERS:
        by = defaultdict(list)
        for r in ex.triage_runs(p):
            by[r.context, r.task.id].append(r)
        for c in multi.CONTEXTS:
            tasks = [rs for (context, _), rs in by.items() if context == c]
            votes = [r for rs in tasks for r in rs]
            e1 = sum(not r.right for r in votes) / len(votes)
            wrong = sum(
                not multi.handoff_right(rs[0].task, multi.vote([r.handoff for r in rs]))
                for rs in tasks
            )
            erring = sum(any(not r.right for r in rs) for rs in tasks)
            print(
                f"{p:<10}{c:<8}{e1:>7.3f}{len(tasks) * eps_3(e1):>10.2f}"
                f"{wrong:>7} of {len(tasks)}{erring:>13} of {len(tasks)}"
            )


if __name__ == "__main__":
    main()
