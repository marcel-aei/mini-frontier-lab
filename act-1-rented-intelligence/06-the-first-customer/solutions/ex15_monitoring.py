"""Exercise 06.15: how fast the weekly re-check finds a live workflow that got worse.

A person re-checks 50 live tickets per workflow every week. If the true failure rate has risen to
0.5 percent, the chance to see at least one wrong ticket in w weeks is 1 - (1 - q)^(50 w). The
same formula gives the re-checks per week that find it within two weeks with 95 percent.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex15_monitoring.py
"""

from __future__ import annotations

import math

from lab.handover.report import MONITOR_PER_WEEK


def main() -> None:
    q = 0.005
    weeks = math.ceil(math.log(0.05) / (MONITOR_PER_WEEK * math.log(1 - q)))
    per_week = math.ceil(math.log(0.05) / (2 * math.log(1 - q)))
    print(f"{MONITOR_PER_WEEK} re-checks per week find a rate of 0.5% within {weeks} weeks (95%)")
    print(f"to find it within two weeks: {per_week} re-checks per week")
    assert 1 - (1 - q) ** (MONITOR_PER_WEEK * weeks) >= 0.95
    assert 1 - (1 - q) ** (MONITOR_PER_WEEK * (weeks - 1)) < 0.95
    assert weeks == 12 and per_week == 299


if __name__ == "__main__":
    main()
