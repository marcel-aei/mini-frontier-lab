"""Exercise 14.16: the break-even over a whole day instead of the peak hour.

The day's traffic is 10 / 1.6 = 6.25 peak hours (``lab.serve.traffic.PROFILE``), so the API bills
1.48 USD for a day at the customer's load. The L40S costs 37 USD for 24 hours and becomes cheaper
from 25 times the load on, still within the 32 it carries in the peak hour. The H100 costs 108 USD
and would need 73 times the load, more than the 64 at which its objectives were measured to hold
(the simulator allows 96). Renting by the hour, or filling the night with batches, moves both
numbers back towards the peak hour's 6.6 and 19 (a calculation).
"""

from __future__ import annotations

from lab.infer import costs
from lab.serve.traffic import PROFILE


def day_even(card: str) -> float:
    """The multiple of the load at which a day of the card costs what the API bills for it."""
    api_day = costs.peak_hour().api_usd * sum(PROFILE) / max(PROFILE)
    return 24 * costs.usd_per_hour(card) / api_day


if __name__ == "__main__":
    carries = {"l40s": 32, "h100": 64}  # the largest measured loads that kept the objectives
    for card, top in carries.items():
        even = day_even(card)
        print(f"{card}: {24 * costs.usd_per_hour(card):.2f} USD per day, equal to the API at "
              f"x{even:.0f}; keeps the objectives at x{top}: "
              f"{'cheaper within its capacity' if even < top else 'not within the measured one'}")  # fmt: skip
    assert day_even("l40s") < carries["l40s"] and day_even("h100") > carries["h100"]
