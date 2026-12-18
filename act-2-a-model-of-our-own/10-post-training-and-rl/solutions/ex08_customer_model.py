"""Exercise 10.8: where is the trained model's gap to the frontier largest, and is it a gap of
reliability or of ability?

The gap is not spread evenly. On level 1 the trained model is 6 points above the best frontier
model in pass@1 and pass^2 (it passes all 32 episodes); on level 2 it is 28 points behind in
pass@1 and 38 in pass^2; on levels 3 and 4 it is 91 and 94 points behind in pass@1 and 100 and
94 in pass^2. On levels 2 and 3, where the model sometimes passes, the gap in pass^2 is larger
than in pass@1, because a task passed once is not a task passed twice; on level 4 both are 94.
The counts show what kind of gap it is: all 16 level-1 tasks pass in every trial, 8 of 16
level-2 tasks pass in every trial and 4 fail in every trial, while 13 of 16 level-3 and 15 of 16
level-4 tasks fail in every trial. On levels 3 and 4 the model does not succeed sometimes; it
does not succeed. With this training that is a gap of ability, which more trials will not close,
not one of reliability; GRPO's tasks were of levels 1 and 2 only, so it says nothing yet about
what reinforcement learning on the larger batches would do.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex08_customer_model.py
"""

from __future__ import annotations

from lab.posttrain import examples as ex


def gaps(stage: str = "GRPO") -> list[tuple[int, float, float]]:
    """Per level: the best frontier model minus the open-weight model, in pass@1 and pass^2."""
    rows = []
    for level in (1, 2, 3, 4):
        ours = ex.open_trials(stage, level)
        theirs = [ex.frontier_trials(p, level) for p in ex.PROVIDERS]
        p1 = max(ex.successes(t)[0] / ex.successes(t)[1] for t in theirs)
        p2 = max(ex.pass_hat(t, 2) for t in theirs)
        k, n = ex.successes(ours)
        rows.append((level, p1 - k / n, p2 - ex.pass_hat(ours, 2)))
    return rows


def always_and_never(stage: str = "GRPO") -> list[tuple[int, int, int, int]]:
    """Per level: tasks that pass in every trial, fail in every trial, and of how many."""
    rows = []
    for level in (1, 2, 3, 4):
        trials = ex.open_trials(stage, level).values()
        rows.append(
            (level, sum(all(t) for t in trials), sum(not any(t) for t in trials), len(trials))
        )
    return rows


if __name__ == "__main__":
    for level, d1, d2 in gaps():
        print(
            f"level {level}: best frontier minus GRPO, pass@1 {d1 * 100:+5.1f}, pass^2 {d2 * 100:+5.1f} points"
        )
    for level, always, never, n in always_and_never():
        print(f"level {level}: {always} of {n} tasks pass every trial, {never} fail every trial")
