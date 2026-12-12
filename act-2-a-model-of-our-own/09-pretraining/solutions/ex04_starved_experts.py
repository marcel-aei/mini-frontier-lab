"""Exercise 09.4: experts without balancing.

Without the bias the router's choice follows its scores alone, and an expert that wins early is
trained more and wins more. In the recorded run without balancing, six of the eight experts of
the last block receive less than 2 percent of the tokens on held-out web text, and two take
almost all of them, about half each. Nearly every token passes through the same two experts of
half width, mixed per token by the router's weights; six experts are dead weight. The loss does
not suffer from it: on the same windows the unbalanced run is about 0.005 bits per byte lower
than the balanced one, an interval that excludes zero.
Balancing pays for using all experts with a little loss at this size and length; whether the
experts' extra parameters pay back is the comparison with the dense model in the lesson.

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
    verdict = "shows it" if diff.clear else "does not show it beyond the interval"
    print(f"no balancing - balanced: {diff} bits per byte; the loss {verdict}")
    assert (loads["moe-s0"] >= 0.02).all()
    assert int((loads["moe-nobalance-s0"] < 0.02).sum()) >= 4  # most experts starve
    assert loads["moe-nobalance-s0"].max() > loads["moe-s0"].max()


if __name__ == "__main__":
    main()
