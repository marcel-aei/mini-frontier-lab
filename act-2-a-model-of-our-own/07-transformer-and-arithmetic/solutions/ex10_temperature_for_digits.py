"""Exercise 07.10: the temperature that calibrates the digits best.

The calibration error on the digits of the customer's held-out documents, at temperatures from
0.8 to 1.3, each with an interval from resampling the 64 windows. Temperature scaling is the
simplest repair of a miscalibrated model; whether it helps here is the question.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex10_temperature_for_digits.py
"""

from __future__ import annotations

from lab.model import examples as ex


def main() -> None:
    temps = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]
    cal = {t: ex.calibration_at(t, digits=True) for t in temps}
    for t, c in cal.items():
        print(f"T = {t:.1f}: ECE on digits {c.ece:.3f} ({c.low:.3f}-{c.high:.3f})")
    best = min(cal, key=lambda t: cal[t].ece)
    one = cal[1.0]
    overlap = cal[best].high >= one.low and one.high >= cal[best].low
    print(
        f"best: T = {best}; its interval {'overlaps' if overlap else 'does not overlap'} the one at T = 1"
    )
    assert overlap  # no temperature in this range is better than 1 beyond the intervals


if __name__ == "__main__":
    main()
