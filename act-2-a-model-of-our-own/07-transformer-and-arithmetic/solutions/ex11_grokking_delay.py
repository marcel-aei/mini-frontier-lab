"""Exercise 07.11: how long each run stays a lookup table.

For every recorded run of modular addition: the step at which training accuracy and test
accuracy pass 99 percent, the delay between the two, and the weight norm at its peak and at the
end. With weight decay the norm peaks while the table is built and falls before the test
accuracy jumps; without weight decay it never falls and the run never generalizes.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex11_grokking_delay.py
"""

from __future__ import annotations

from lab.model import examples as ex
from lab.model.grokking import grok_step


def main() -> None:
    rows = {}
    for name, log in ex.grok_logs().items():
        train, test = grok_step(log, key="train_acc"), grok_step(log)
        norms = [r["weight_norm"] for r in log]
        peak, end = max(norms), norms[-1]
        rows[name] = (train, test, peak, end)
        delay = f"{test - train:,} steps" if train is not None and test is not None else "never"
        print(
            f"{name:<20} train 99% {train}, test 99% {test}, delay {delay}; norm peak {peak:,.0f}, end {end:,.0f}"
        )
    for name in ("grokking", "grokking-seed1", "grokking-seed2"):
        train, test, peak, end = rows[name]
        assert test - train > 5000 and end < peak / 2
    train, test, peak, end = rows["grokking-no-decay"]
    assert test is None and end == peak


if __name__ == "__main__":
    main()
