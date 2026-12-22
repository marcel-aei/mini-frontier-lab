"""Exercise 13.11: how many times longer than the median is the 99th percentile of the chat's
first token, at each simulated load?

At low load both are about one step, and the ratio is small. As the load grows, the median stays
near a step for a long time while the 99th percentile catches the bursts, so the ratio grows with
every load, from 1.3 at x1 to 2.3 at x64, the largest load simulated. Far past saturation the
median would grow too, because almost every request would wait. A median-only dashboard looks
calmest where the tail has moved the furthest from it.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex11_tail_ratio.py
"""

from __future__ import annotations

from lab.serve import examples as X


def tail_ratios() -> dict[int, float]:
    runs = X.simulations()["runs"]
    out = {}
    for name, r in runs.items():
        if name.startswith("qwen-x") and name[6:].isdigit():
            chat = r["summary"]["reports"]["chat"]
            out[r["scale"]] = chat["p99"]["ttft"] / chat["p50"]["ttft"]
    return dict(sorted(out.items()))


if __name__ == "__main__":
    ratios = tail_ratios()
    for s, q in ratios.items():
        print(f"x{s:<3d} p99 / p50 of the first token: {q:5.1f}")
    print(f"largest at x{max(ratios, key=ratios.get)}")
    assert all(q >= 1 for q in ratios.values())
