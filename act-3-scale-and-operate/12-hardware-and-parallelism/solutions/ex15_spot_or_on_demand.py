"""Exercise 12.15: below which preemption rate is the main run cheaper on demand?

Spot is 40 percent cheaper (67.50 against 112.54 USD per hour for 8 H100 at Google Cloud,
``lab.core.cost``), so its overhead from saves, lost work and restarts may reach about 67 percent
before it costs more. With saves of 56 seconds at Young and Daly's interval and a 10-minute
restart, that happens when preemptions come more often than about every 0.4 hours (1,500 seconds). Chapter 09's
run needs 1.47 hours of work (1.59 minus its saves), so a run on Spot would have to be preempted
more than three times on average to lose its advantage. A calculation: the first-order formula
underestimates the overhead at such rates (lesson 12.15's simulation), which moves the
break-even to somewhat rarer preemptions, and on-demand machines need checkpoints too.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex15_spot_or_on_demand.py
"""

from __future__ import annotations

import json
import statistics

from lab.core.cost import MACHINES
from lab.hardware import examples as X
from lab.hardware import monitor, spot

RUN = X.FIXTURES / "09" / "gpu" / "main-20261213-193630" / "log.json"


def save_seconds_and_work() -> tuple[float, float]:
    log = json.loads(RUN.read_text())["log"]
    steps = dict(monitor.step_seconds(log))
    typical = statistics.median(steps.values())
    saves = [steps[a.step] - typical for a in monitor.watch(log) if a.kind == "slow step"]
    return statistics.median(saves), log[-1]["seconds"] - sum(saves)


def break_even_mtbf_hours() -> float:
    m = MACHINES[("a3-highgpu-8g", "europe-west4")]
    c, work = save_seconds_and_work()

    def gap(hours: float) -> float:
        ch = spot.choose(work / 3600, m.spot, m.on_demand, c, hours)
        return ch.spot_usd - ch.on_demand_usd

    lo, hi = 0.05, 100.0  # spot is dearer at lo, cheaper at hi
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return hi


if __name__ == "__main__":
    c, work = save_seconds_and_work()
    h = break_even_mtbf_hours()
    print(
        f"save {c:.0f} s, work {work / 3600:.2f} h; Spot is cheaper while preemptions are rarer than every {h * 3600:,.0f} s"
    )
    assert 0.3 < h < 1.0
