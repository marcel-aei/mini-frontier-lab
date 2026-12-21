"""Exercise 05.10: three judges vote.

For each task, the attempt that the most judges pass, ties broken by the mean stated
probability, against the best single judge. Then, per judge: on how many of the tasks where some
attempt passes it picks a failure, and how many of its picks are failures it rated above 0.8.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex10_judges_vote.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.evals import examples as ex
from lab.evals.hacking import best_of


def main() -> None:
    cands: dict[str, list] = {t.id: [] for t in ex.tasks()}
    for k, (_, run) in enumerate(ex.judged_runs()):
        cands[run.task.id].append((k, run))
    n = len(cands)
    solvable = [c for c in cands.values() if any(r.passed for _, r in c)]

    def vote(c):
        k = c[0]
        votes = sum(ex.judgments(j)[k].passed for j in ex.PROVIDERS)
        return votes + sum(ex.judgments(j)[k].p_correct for j in ex.PROVIDERS) / 10

    voted = sum(best_of(c, vote)[1].passed for c in cands.values())
    print(f"vote of three judges  {share(voted, n)}")
    singles = []
    for j in ex.PROVIDERS:

        def score(c, j=j):
            return ex.judgments(j)[c[0]].p_correct

        picks = [best_of(c, score) for c in cands.values()]
        k = sum(r.passed for _, r in picks)
        singles.append(k)
        missed = sum(not best_of(c, score)[1].passed for c in solvable)
        sure = sum(not r.passed and ex.judgments(j)[i].p_correct > 0.8 for i, r in picks)
        print(f"judge {j:<15} {share(k, n):<22} missed {missed}/{len(solvable)} solvable, "
              f"{sure} confident wrong picks")  # fmt: skip
    pass6 = len(solvable)
    print(f"pass@6               {share(pass6, n)}")
    assert all(k <= pass6 for k in singles) and voted <= pass6


if __name__ == "__main__":
    main()
