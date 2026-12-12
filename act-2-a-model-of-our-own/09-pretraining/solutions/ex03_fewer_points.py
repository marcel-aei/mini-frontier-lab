"""Exercise 09.3: the scaling fit without the smallest shape of every budget.

A parabola through five points becomes a parabola through four, all on the side of larger
models. Where the valley's minimum lies well inside the remaining points, it hardly moves: at
1e14 FLOPs the best size goes from 756,000 to 762,000 parameters. Where the smallest shape held
up the left wall, the minimum is no longer measured but extrapolated: at 1e13 the two smallest
shapes are almost equal (2.142 and 2.147 bits per byte), the minimum sits at the edge of the
measured range, and without the smallest one the parabola puts it at 90,000 instead of 196,000,
outside every point it was fitted to. The exponent of the power fit follows the weakest valley:
0.58 with all points, 0.93 without the smallest. A scaling fit is as good as its worst
bracketed minimum; a valley whose minimum is not between two measured points should get
another, smaller shape before it is used.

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
    assert 0.9 < fewer[-1].n_opt / full[-1].n_opt < 1.1  # a bracketed minimum stays
    assert fewer[0].n_opt / full[0].n_opt < 0.6  # a minimum at the edge moves
    assert e_fewer > e_full + 0.2


if __name__ == "__main__":
    main()
