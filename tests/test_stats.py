import pytest

from lab.core.stats import error_bars, share, wilson


def test_wilson_matches_known_values():
    lo, hi = wilson(69, 80)
    assert lo == pytest.approx(0.770, abs=0.002) and hi == pytest.approx(0.922, abs=0.002)
    assert wilson(0, 10)[0] == 0.0 and wilson(10, 10)[1] == 1.0


def test_share_and_error_bars():
    assert share(69, 80) == "86% (69/80, 77-92%)"
    # a narrow interval is never rounded to a single number
    assert share(3000, 3000) == "100% (3000/3000, 99.9-100.0%)"
    assert share(0, 1000) == "0% (0/1000, 0.0-0.4%)"
    assert share(21_044, 22_411) == "94% (21044/22411, 93.6-94.2%)"
    down, up = error_bars(24, 24)
    assert up == 0.0 and down > 0.1  # 24 of 24 still leaves room below
