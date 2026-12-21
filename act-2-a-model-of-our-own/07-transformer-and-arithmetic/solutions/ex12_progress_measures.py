"""Exercise 07.12: which signal moves first on the way to generalization?

Three quantities change between memorization and generalization: the weight norm falls from its
peak, the embedding's share on the frequencies the run uses at its end grows, and the test
accuracy rises. For each, the step at which it has moved a tenth of its way from start to end
(the weight norm from its peak), and the step at which it has moved half its way, for the
three seeds with weight decay.

The answer: a tenth of the way, the two measures of the weights lead the test accuracy by
3,500 steps or more (weight norm near step 1,500, frequency share near 2,800, test accuracy
after step 6,000). Half of the way, the order changes: the frequency share comes last, because
the share grows fully only once the lookup table, which the norm spends on all frequencies, is
gone. The weights announce the algorithm early; they do not say when it will be finished.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex12_progress_measures.py
"""

from __future__ import annotations

import numpy as np

from lab.model import examples as ex


def progress(log: list[dict]) -> dict[str, np.ndarray]:
    norm = np.array([r["weight_norm"] for r in log])
    freq = np.array([r["embed_freq_norms"][1:] for r in log]) ** 2
    top = freq[-1].argsort()[-5:]  # the five frequencies the run uses most at the end
    peak = norm.argmax()
    return {
        "weight norm": np.where(
            np.arange(len(log)) < peak, 0.0, (norm[peak] - norm) / (norm[peak] - norm[-1])
        ),
        "frequency share": (lambda s: (s - s[0]) / (s[-1] - s[0]))(
            freq[:, top].sum(1) / freq.sum(1)
        ),
        "test accuracy": (lambda a: (a - a[0]) / (a[-1] - a[0]))(
            np.array([r["test_acc"] for r in log])
        ),
    }


def first_step(log: list[dict], fraction: np.ndarray, at: float) -> int:
    return log[int(np.argmax(fraction >= at))]["step"]


def main() -> None:
    for name in ("grokking", "grokking-seed1", "grokking-seed2"):
        log = ex.grok_logs()[name]
        moved = progress(log)
        tenth = {k: first_step(log, v, 0.1) for k, v in moved.items()}
        half = {k: first_step(log, v, 0.5) for k, v in moved.items()}
        print(f"{name:<16} a tenth: {tenth}")
        print(f"{'':<16} half:    {half}")
        assert tenth["weight norm"] < tenth["frequency share"] < tenth["test accuracy"] - 3000
        assert half["weight norm"] < half["test accuracy"] < half["frequency share"]


if __name__ == "__main__":
    main()
