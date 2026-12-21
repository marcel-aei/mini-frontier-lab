"""Exercise 12.15: how rare must preemptions be for a preemptible machine to pay?

The preemptible price at Nebius moves with demand, so the question is asked for three prices of
eight H100 against 36 USD per hour on demand. A preemptible machine may lose 36 / price - 1 of its
time to saves, lost work and restarts before it costs more. With saves of 56 seconds at Young and
Daly's interval and a 10-minute restart, both cost the same when preemptions come every 920
seconds at 18 USD per hour, every 2,190 at 24 and every 7,620 at 30. Chapter 09's run needs 1.47
hours of work (1.59 minus its saves): at half the price it could be preempted several times and
still cost less, at 30 USD not even once on average. The discount decides, and it has to be looked
up on the day of the launch.

A calculation. The first-order formula underestimates the overhead when preemptions come often:
simulated at its own break-even points, the run costs 63 and 57 USD at 18 and 24 USD per hour,
against 53 on demand, so there the true break-even lies at rarer preemptions; at 30 it agrees. A
run on demand needs checkpoints too, which the comparison leaves out.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex15_spot_or_on_demand.py
"""

from __future__ import annotations

import json
import statistics

from lab.core.cost import machine_price
from lab.hardware import examples as X
from lab.hardware import monitor, spot
from lab.pretrain.gpu import H100_X8

RUN = X.FIXTURES / "09" / "gpu" / "main-20261213-193630" / "log.json"


def save_seconds_and_work() -> tuple[float, float]:
    log = json.loads(RUN.read_text())["log"]
    steps = dict(monitor.step_seconds(log))
    typical = statistics.median(steps.values())
    saves = [steps[a.step] - typical for a in monitor.watch(log) if a.kind == "slow step"]
    return statistics.median(saves), log[-1]["seconds"] - sum(saves)


def break_even_mtbf_hours(preemptible: float, on_demand: float) -> float:
    c, work = save_seconds_and_work()

    def gap(hours: float) -> float:
        ch = spot.choose(work / 3600, preemptible, on_demand, c, hours)
        return ch.spot_usd - ch.on_demand_usd

    lo, hi = 0.01, 1000.0  # preemptible is dearer at lo, cheaper at hi
    for _ in range(60):
        mid = (lo * hi) ** 0.5
        lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    return hi


if __name__ == "__main__":
    c, work = save_seconds_and_work()
    on_demand = machine_price(H100_X8)
    print(f"save {c:.0f} s, work {work / 3600:.2f} h, on demand {on_demand:.2f} USD per hour")
    hours = []
    for price in (on_demand / 2, 24.0, 30.0):
        h = break_even_mtbf_hours(price, on_demand)
        run = spot.choose(work / 3600, price, on_demand, c, h).spot_hours
        hours.append(h)
        m, save = h * 3600, c
        sim = spot.simulate(work, spot.young_daly(save, m), save, m, 600.0).mean() / 3600
        print(
            f"preemptible at {price:5.2f} USD: cheaper while preemptions are rarer than every "
            f"{h * 3600:6,.0f} s, {run / h:.1f} per run; simulated there: "
            f"{sim * price:.0f} USD against {work / 3600 * on_demand:.0f} on demand"
        )
    assert hours == sorted(hours) and 0.2 < hours[0] < 0.3 and hours[2] > work / 3600
