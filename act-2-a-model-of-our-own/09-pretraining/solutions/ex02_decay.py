"""Exercise 09.2: what each half of a WSD decay buys.

The branch for 1,000 steps starts from the long run's snapshot at step 800 and decays its
learning rate linearly to zero by step 1,000; the long run stays flat. Both are scored every
100 steps on the same validation windows, so the gap at steps 900 and 1,000 is the decay's
effect. The numbers this solution prints are the recorded ones; the assertions hold the
pattern the lesson relies on: the branch is below the flat run at both steps, and the gap at
the end is larger than halfway. Most of the gain comes late, when the rate is small: the
flat run's loss is dominated by the noise of large steps, which a small rate averages away.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex02_decay.py
"""

from __future__ import annotations

from lab.pretrain import examples as ex


def main() -> None:
    long_steps, long_vals = ex.record("sched-wsd-1500").evals("val_bpb")
    branch_steps, branch_vals = ex.record("sched-wsd-1000").evals("val_bpb")
    flat = dict(zip(long_steps, long_vals, strict=True))
    start = flat[800]
    gaps = {}
    for step, value in zip(branch_steps, branch_vals, strict=True):
        gaps[step] = flat[step] - value
        print(f"step {step}: branch {value:.4f}, flat run {flat[step]:.4f}, gap {gaps[step]:+.4f}")
    first, second = gaps[900], gaps[1000] - gaps[900]
    print(
        f"snapshot at 800: {start:.4f}; gap gained in the first half {first:+.4f}, second {second:+.4f}"
    )
    assert gaps[900] > 0 and gaps[1000] > gaps[900]


if __name__ == "__main__":
    main()
