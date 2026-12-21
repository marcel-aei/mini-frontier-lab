"""Exercise 09.14: the best size at twice the main run's compute, from the bracketed budgets only.

The two budgets whose minimum lies between measured sizes, 1e17 and 3e17 FLOPs, give an exponent
of 0.53. Extended to 2.8e19 FLOPs, twice the main run's compute, the fit puts the best size at
about 690 million parameters, 1.44 times the 479 million it gives at the main run's compute:
twice the compute buys 2 ** 0.53 = 1.44 times the parameters and 2 ** 0.47 = 1.39 times the
tokens. That model would read about 8 tokens per parameter, a little below the 10 the main run
used and the ratio the sweep measured at its largest minimum. With an exponent this close to 0.5
the ratio moves slowly with compute, which is why keeping the ratio was a safe way to size the
run. With all three
budgets (exponent 0.60) the answer would be 980 million parameters at 4 tokens per parameter: the
unbracketed budget alone moves the prediction by 40 percent. Both are extrapolations over a
factor of 90 in compute, and neither is a measurement.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex14_twice_the_budget.py
"""

from __future__ import annotations

from lab.pretrain import examples as ex
from lab.pretrain import scaling


def main() -> None:
    sweep = ex.gpu_sweep()
    valleys = [scaling.isoflop_valley(points, budget) for budget, points in sweep.items()]
    main_run = ex.gpu_run("main")["meta"]
    # FLOPs per token and parameter as the main run counted them (attention included)
    per_param = main_run["flops"] / (main_run["tokens"] * main_run["size"])
    c = 2 * main_run["flops"]
    out = {}
    for label, chosen in {"bracketed": valleys[1:], "all three": valleys}.items():
        e, k = scaling.power_fit([v.budget for v in chosen], [v.n_opt for v in chosen])
        n = k * c**e
        ratio = c / (per_param * n * n)
        out[label] = (e, n, ratio)
        print(f"{label}: e = {e:.2f}, best size {n / 1e6:.0f} M, {ratio:.1f} tokens per parameter")
    print(f"main run: {main_run['tokens'] / main_run['size']:.1f} tokens per parameter")
    e, n, ratio = out["bracketed"]
    assert 0.5 < e < 0.56
    assert 600e6 < n < 800e6 and 6 < ratio < 10
    assert out["all three"][1] > 1.3 * n  # the unbracketed budget moves the answer


if __name__ == "__main__":
    main()
