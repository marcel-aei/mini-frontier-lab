"""Exercise 09.3: the scaling fit without the smallest shape of every budget.

A parabola through five points becomes a parabola through four, all on the side of larger
models. Where the valley's minimum lies between the remaining points, it moves little; where
the smallest shape held up the left wall of the valley, the minimum moves and the exponent of
the power fit with it. The solution prints both fits; the assertion holds what makes the
exercise's point: the fit with fewer points is still a valley at every budget, and the best
sizes stay within a factor of two of the full fit's, while the exponent can move by more than
its value suggests. Three budgets and four or five points each are few, and the exponent
inherits every wobble of three minima.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex03_fewer_points.py
"""

from __future__ import annotations

from lab.pretrain import examples as ex
from lab.pretrain import runs, scaling


def main() -> None:
    full = ex.valleys()
    fewer = [scaling.isoflop_valley(ex.iso_points(b)[1:], b) for b in runs.BUDGETS]
    for a, b in zip(full, fewer, strict=True):
        print(
            f"{a.budget:.0e}: best N {a.n_opt:,.0f} with all, {b.n_opt:,.0f} without the smallest"
        )
    e_full, _ = scaling.power_fit([v.budget for v in full], [v.n_opt for v in full])
    e_fewer, _ = scaling.power_fit([v.budget for v in fewer], [v.n_opt for v in fewer])
    print(f"exponent: {e_full:.2f} with all points, {e_fewer:.2f} without the smallest")
    for a, b in zip(full, fewer, strict=True):
        assert 0.5 < b.n_opt / a.n_opt < 2


if __name__ == "__main__":
    main()
