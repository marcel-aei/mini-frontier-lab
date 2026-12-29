"""Exercise 15.8: when does each signal cross its best target, and what does the delay cost?

From the recorded replica that gets no help. A signal that is above its target before nine is not
early, it is always on: it orders the replica because of the ordinary load, and even that replica
comes after nine. The one that waits for a queue is late by minutes, and to its delay comes the
start of the replica.
"""

from __future__ import annotations

import numpy as np

from lab.ops import examples as E
from lab.serve import traffic

NINE = 9 * 3600


def best(signal: str) -> dict:
    """The target with the most chat requests in time, and of those the cheapest."""
    return max(E.followed(signal), key=lambda r: (r["reports"]["chat"]["met"], -r["gpu_hours"]))


if __name__ == "__main__":
    sim, one = E.fleets(), E.fixed(1)["looks"]
    asked = traffic.day(sim["seed"], sim["scale"], tuple(sim["window"]))
    arrivals = np.sort([r.arrival for r in asked if r.after is None])
    at, noticed = np.array(one["at"]), {}
    for signal in ("gpu", "waiting", "cache", "open"):
        target = best(signal)["target"]
        above = np.array(one[signal]) > 1.1 * target  # the autoscaler's slack
        first = at[np.argmax(above)]
        noticed[signal] = first - NINE
        answers = first + sim["start_seconds"]
        arrived = int(((arrivals >= NINE) & (arrivals < answers)).sum())
        print(f"{signal:8s} target {target:<5g} crossed {first - NINE:+5.0f} s from nine; a replica "
              f"ordered then answers at {answers - NINE:+5.0f} s, {arrived:,} tasks after nine")  # fmt: skip
    assert noticed["gpu"] < 0 and noticed["waiting"] > 0 and noticed["open"] < 0
