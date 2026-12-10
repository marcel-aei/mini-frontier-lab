"""Exercise 05.3: the threshold of a judge.

For each judge, on the first trials: the threshold on its stated probability that maximizes
kappa against the verifier, and the lowest threshold at which it passes at most 10 percent of
the failures, with what that costs in successes it fails. Both thresholds are then applied to the
second trials.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex03_judge_threshold.py
"""

from __future__ import annotations

from lab.evals import examples as ex
from lab.evals.judge import agreement

GRID = [i / 20 for i in range(1, 20)]


def split():
    n = len(ex.tasks())
    judged = ex.judged_runs()
    first = [i for i in range(len(judged)) if i % (2 * n) < n]
    second = [i for i in range(len(judged)) if i % (2 * n) >= n]
    labels = [r.passed for _, r in judged]
    return labels, first, second


def at(labels, probs, idx, threshold):
    return agreement([labels[i] for i in idx], [probs[i] >= threshold for i in idx])


def main() -> None:
    labels, first, second = split()
    for j in ex.PROVIDERS:
        probs = [x.p_correct for x in ex.judgments(j)]
        best = max(GRID, key=lambda t: at(labels, probs, first, t).kappa)
        strict = min((t for t in GRID if 1 - at(labels, probs, first, t).tnr <= 0.10), default=0.95)
        for name, t in (("0.50", 0.5), ("max kappa", best), ("FPR <= 10%", strict)):
            a, b = at(labels, probs, first, t), at(labels, probs, second, t)
            print(
                f"{j:<10}{name:<11} t={t:.2f}  first: kappa {a.kappa:.2f} TPR {a.tpr:.2f} "
                f"TNR {a.tnr:.2f}  second: kappa {b.kappa:.2f} TPR {b.tpr:.2f} TNR {b.tnr:.2f}"
            )
        assert at(labels, probs, first, best).kappa >= at(labels, probs, first, 0.5).kappa
        assert 1 - at(labels, probs, first, strict).tnr <= 0.10 or strict == 0.95


if __name__ == "__main__":
    main()
