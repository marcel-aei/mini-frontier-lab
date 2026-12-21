"""Exercise 09.13: how noisy CORE is with 500 items per task.

The formula of the lesson gives each task's standard error from its accuracy and number of
items; CORE's is the root of the summed squares over 22. For the base model the 95 percent
interval is CORE plus or minus 0.015, from the formula (0.0145) and from the bootstrap (0.0143)
alike: the score 0.018 lies between 0.004 and 0.033. The interval is almost as wide as the
score.

A difference between two models scored on the same items is less noisy than two separate
scores, because both models get many of the same items right or wrong. The mixture against the
base model: -0.005, interval -0.016 to +0.005, a half-width of 0.011 against 0.021 for two
unpaired scores. The half-width falls with one over the root of the items per task, so a
half-width of 0.01 needs about 580 items per task, more than the 500 nanochat uses during
training, and more than six tasks have in all (COPA 100, the repeat-copy task 32, Winograd 273,
LSAT 230, operators 210, OpenBookQA 500). Even with every item, a difference of 0.01 between
two models this close to chance stays at the edge of the noise, while the same two models
differ by 0.028 bits per byte, three times the seed noise. That is a property of a thresholded
score near chance, not of the implementation.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex13_core_noise.py
"""

from __future__ import annotations

import math

from lab.pretrain import core
from lab.pretrain import examples as ex


def formula_half_width(result: dict) -> float:
    var = 0.0
    for label, hits in result["hits"].items():
        a, n, c = sum(hits) / len(hits), len(hits), core.chance(label) / 100
        var += a * (1 - a) / n / (1 - c) ** 2
    return 1.96 * math.sqrt(var) / len(result["hits"])


def main() -> None:
    cpu = ex.core_cpu()
    base, moe = cpu["base-s0"], cpu["moe-s0"]
    point, low, high = core.interval(base)
    print(f"base model: CORE {point:.4f}, bootstrap {low:.4f} to {high:.4f}")
    print(f"half-width: formula {formula_half_width(base):.4f}, bootstrap {(high - low) / 2:.4f}")
    d, dl, dh = core.interval(moe, base)
    half = (dh - dl) / 2
    unpaired = math.hypot(formula_half_width(base), formula_half_width(moe))
    print(
        f"mixture - base: {d:+.4f} ({dl:+.4f} to {dh:+.4f}), paired half-width {half:.4f}, unpaired {unpaired:.4f}"
    )
    needed = 500 * (half / 0.01) ** 2
    print(f"items per task for a paired half-width of 0.01: about {needed:,.0f}")
    sizes = {t.label: len(core.items(t)) for t in core.TASKS}
    small = {k: n for k, n in sizes.items() if n < needed}
    print(f"tasks with fewer items than that in all: {small}")
    assert abs(formula_half_width(base) - (high - low) / 2) < 0.004
    assert half < unpaired  # pairing helps
    assert small  # some tasks cannot supply them


if __name__ == "__main__":
    main()
