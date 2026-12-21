"""Exercise 15.4: the same saved seconds, for the night job and for a replica at nine o'clock.

For the night nobody waits: a second is worth what the GPU costs in it. In the morning, every task
that arrives before the replica answers goes to an engine that is already full. The saving is free
to switch on, so both get it; money or work beyond that is only justified in the morning.
"""

from __future__ import annotations

import numpy as np

from lab.core import cost
from lab.ops import examples
from lab.serve import traffic

NINE, SCALE = 9 * 3600, 16

if __name__ == "__main__":
    slow, quick = (
        float(np.mean([examples.pull_seconds(s) for s in examples.gpu(run)["starts"]
                       if s.get("found", "nothing") == "nothing"]))
        for run in (examples.BRINGUP, examples.START)
    )  # fmt: skip
    saved = slow - quick
    price = cost.machine_price(examples.gpu(examples.START)["gpu_machine"])
    night = saved / 3600 * price
    print(f"{saved:.0f} s less for the image: {night:.3f} USD per night, {365 * night:.0f} a year")

    arrivals = [r for r in traffic.day(15, SCALE, (9.0, 9.25)) if r.after is None]
    start = float(np.mean([s["seconds"] for s in examples.started("nothing")]))
    # the replica is ordered at nine: who comes before it answers, with and without the saving
    before = {t: [r for r in arrivals if r.arrival < NINE + t] for t in (start, start + saved)}
    quick_n, slow_n = (len(before[t]) for t in (start, start + saved))
    people = sum(r.cls != "batch" for r in before[start + saved]) - sum(
        r.cls != "batch" for r in before[start]
    )
    print(f"at x{SCALE}, ordered at nine: {slow_n} tasks come before the replica, {quick_n} with the "
          f"saving; of the {slow_n - quick_n} between, {people} are chats and tickets")  # fmt: skip
    assert night < 0.05 and slow_n - quick_n > 20
    assert quick_n > 0.8 * slow_n  # most tasks still come before it
