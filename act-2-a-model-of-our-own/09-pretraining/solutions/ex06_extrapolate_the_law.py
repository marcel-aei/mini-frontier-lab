"""Exercise 09.6: fit the law on two budgets, predict the third.

Fitted on the ten runs at 1e13 and 3e13 FLOPs, the parametric law predicts the five runs at 1e14
to within 0.05 bits per byte, about twice the error of the law fitted on all fifteen. A factor of
three and a third beyond its data it is still in the right place; the exponents move (alpha from
0.86 to 0.94), and so does the best size it recommends. Each step further out multiplies that
uncertainty, which is why the GPU run is sized by a GPU sweep.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex06_extrapolate_the_law.py
"""

from __future__ import annotations

from lab.pretrain import examples as ex
from lab.pretrain import runs, scaling


def main() -> None:
    points = {b: ex.iso_points(b) for b in runs.BUDGETS}
    small = scaling.fit_law([p for b in runs.BUDGETS[:2] for p in points[b]])
    full = scaling.fit_law([p for b in runs.BUDGETS for p in points[b]])
    errors = {}
    for name, law in (("two budgets", small), ("all three", full)):
        errors[name] = [law.loss(p.n, p.d) - p.loss for p in points[1e14]]
        n_opt, _ = law.optimum(1e14)
        print(
            f"{name:>11}: alpha {law.alpha:.2f}, beta {law.beta:.2f}; errors at 1e14 "
            + ", ".join(f"{e:+.3f}" for e in errors[name])
            + f"; best size at 1e14 {n_opt:,.0f}"
        )
    worst = {k: max(abs(e) for e in v) for k, v in errors.items()}
    assert worst["two budgets"] < 0.06 and worst["two budgets"] > worst["all three"]


if __name__ == "__main__":
    main()
