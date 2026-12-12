"""Exercise 09.4: experts without balancing.

Without the bias the router's choice follows its scores alone, and an expert that wins early is
trained more and wins more. In the recorded run without balancing, two of the eight experts of
the last block receive no tokens at all on held-out web text, and two others take 73 percent of
them between them; with balancing every expert takes between 12 and 14 percent. Two experts are
dead weight, and most tokens pass through the same pair of half-width experts.
The loss barely shows it. On the same windows the unbalanced run is 0.003 bits per byte worse,
an interval that excludes zero, but two seeds of the same model differ by 0.009: a difference
three times smaller than the seed noise is not a result. The cost of imbalance is not in the
loss at this size; it is memory that does no work and, with experts on separate GPUs, a GPU that
limits every step.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex04_starved_experts.py
"""

from __future__ import annotations

from lab.pretrain import data
from lab.pretrain import examples as ex


def main() -> None:
    val = data.replay_data().val
    loads = {}
    for name in ("moe-nobalance-s0", "moe-s0"):
        share = ex.expert_loads(ex.record(name), val)[-1]
        loads[name] = share
        starved = int((share < 0.02).sum())
        print(f"{name}: shares {[round(float(x), 3) for x in share]}, below 2 percent: {starved}")
    diff = ex.paired(ex.record("moe-nobalance-s0"), ex.record("moe-s0"))
    noise = ex.paired(ex.record("base-s1"), ex.record("base-s0"))
    print(f"no balancing - balanced: {diff} bits per byte")
    print(f"seed noise of the dense model: {noise} bits per byte")
    print("beyond the seed noise" if abs(diff.diff) > abs(noise.diff) else "inside the seed noise")
    assert (loads["moe-s0"] >= 0.02).all()
    unbalanced = loads["moe-nobalance-s0"]
    assert int((unbalanced < 0.02).sum()) >= 2  # experts starve
    assert sum(sorted(unbalanced)[-2:]) > 0.6  # two take most tokens
    assert unbalanced.max() > loads["moe-s0"].max()


if __name__ == "__main__":
    main()
