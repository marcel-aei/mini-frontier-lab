"""Interview exercise 15 (without AI): reference solution, for comparing afterwards.

1. A service answers 1,000 requests a day, evenly over ten hours, on 20 working days in four weeks.
   Its objective: 99 percent within the time limit over the four weeks. How many requests may
   miss it? The only GPU fails for three quarters of an hour and nothing takes over. What share
   of the budget is gone? At which burn rate is it spent during the outage?
2. An alarm shall ring when one hour has used 2 percent of the four weeks' budget, a second one
   when six hours have used 5 percent. Which burn rates are that, with time counted around the
   clock? How long after the start of a full outage does each ring? Write the alarm in NumPy, from
   the misses and requests of each minute. At night four requests come in an hour and one of them
   is slow: what does the alarm do, and what do you change?
3. The service solves 44 percent of its tasks. A new version may be four points worse. How many
   requests must the new version answer until that is found with 80 percent power, at 5 percent
   false alarms (one-sided), if it gets 5 percent of the traffic? How many days is that? Name two
   ways to a faster answer.
"""

from __future__ import annotations

import math

import numpy as np

# 1. 20,000 requests, 1 percent: 200 may miss. three quarters of an hour at 100 an hour: 75 misses, 37.5 percent
# of the budget in one outage; the third one breaks the objective. During it everything misses, and
# 1 percent is allowed: burn rate 100.
allowed = 20 * 1000 * 0.01
lost = 1000 / 10 * 45 / 60


# 2. Four weeks have 672 hours. At burn rate b, h hours use b * h / 672 of the budget:
# b = 0.02 * 672 / 1 = 13.4 and 0.05 * 672 / 6 = 5.6. In a full outage the window's share of
# misses must reach b * 1 percent: 13.4 percent of an hour, 8.1 min, and 5.6 percent of six
# hours, 20.2 min, if requests came evenly before.
def threshold(share: float, hours: float) -> float:
    return share * 28 * 24 / hours


def rings(missed: np.ndarray, total: np.ndarray, hours: int, burn: float, least: int = 1) -> int:
    """The first minute at which the window of ``hours`` burns at ``burn`` or faster, or -1."""
    m, n = (np.convolve(x, np.ones(hours * 60))[: len(x)] for x in (missed, total))
    on = (m >= burn * 0.01 * n) & (m >= least)
    return int(np.argmax(on)) if on.any() else -1


# At night one of four is 25 percent, burn rate 25: the alarm wakes somebody for a single slow
# answer. Ask for a least number of misses in the window as well, or send test requests, so that
# the share means something; a longer window alone only delays the same mistake.


# 3. The difference of two shares has the variance p (1 - p) (1 / n_new + 1 / n_old), and the old
# version gets 19 times as many. n_new = (1.645 + 0.842)^2 * p (1 - p) * (1 + 1/19) / 0.04^2,
# with p about 0.44: about 1,000 requests; at 50 a day 20 working days.
# Faster: give the new version more traffic (at half and half each one needs about 1,900, which
# takes 4 days, but half of the customers get the new version), or watch a signal that moves more,
# such as stops at the step limit; or replay recorded tasks through both, before any customer.
def canary(p: float, drop: float, share: float) -> float:
    ratio = share / (1 - share)
    return (1.645 + 0.842) ** 2 * p * (1 - p) * (1 + ratio) / drop**2


if __name__ == "__main__":
    print(
        f"1. {allowed:.0f} requests may miss; the outage costs {lost:.0f}, {lost / allowed:.1%} of them"
    )
    assert (allowed, lost) == (200, 75)

    fast, slow = threshold(0.02, 1), threshold(0.05, 6)
    total = np.full(24 * 60, 100 / 60)
    missed = np.where(np.arange(len(total)) >= 600, total, 0.0)
    after = [rings(missed, total, h, b) - 600 + 1 for h, b in ((1, fast), (6, slow))]
    print(
        f"2. burn rates {fast:.1f} and {slow:.1f}; they ring in minute {after[0]} and {after[1]} of the outage"
    )
    assert after == [math.ceil(0.01 * fast * 60), math.ceil(0.01 * slow * 360)]
    night, one = np.zeros(480), np.zeros(480)
    night[::15], one[240] = 1, 1
    woken = rings(one, night, 1, fast), rings(one, night, 1, fast, least=3)
    print(
        f"   one slow answer at night: rings in minute {woken[0]}; with at least 3 misses: {woken[1]}"
    )
    assert woken == (240, -1)

    few, even = canary(0.44, 0.04, 0.05), canary(0.44, 0.04, 0.5)
    print(f"3. {few:.0f} requests, {few / 50:.0f} days at 5 percent of the traffic; "
          f"half and half: {even:.0f}, {even / 500:.0f} days")  # fmt: skip
    assert 980 < few < 1020 and 1850 < even < 1950
