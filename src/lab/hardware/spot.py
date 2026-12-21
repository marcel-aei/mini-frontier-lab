"""Checkpoints on preemptible machines: how often to save, and what a preemption costs.

A preemptible (Spot) machine usually costs a fraction of the on-demand price, and the provider
may take it back at any time. Work since the last checkpoint is lost, and a restart costs setup time. Saving more
often loses less work but spends more time saving. With ``C`` the seconds a checkpoint takes and
``M`` the mean time between preemptions, the time lost per second of work is about

    C / tau + (tau / 2 + R) / M

for an interval ``tau`` and a restart time ``R``: the first term saves, the second loses half an
interval on average per preemption. Its minimum is at Young and Daly's interval
``tau = sqrt(2 C M)``. ``simulate`` draws preemptions to check the formula, and ``choose`` puts the
two prices next to each other. A resumed run must continue exactly where it stopped: weights,
optimizer state, the position in the data, and the random generator (``lab.pretrain.train``
keeps all four in its snapshots; ``resumed_equal`` checks it).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def young_daly(save_seconds: float, mtbf_seconds: float) -> float:
    """The checkpoint interval that minimizes the expected overhead (first order)."""
    return math.sqrt(2 * save_seconds * mtbf_seconds)


def overhead(
    interval: float, save_seconds: float, mtbf_seconds: float, restart_seconds: float = 0.0
) -> float:
    """Expected seconds lost per second of useful work (a calculation)."""
    return save_seconds / interval + (interval / 2 + restart_seconds) / mtbf_seconds


def simulate(
    work_seconds: float,
    interval: float,
    save_seconds: float,
    mtbf_seconds: float,
    restart_seconds: float = 0.0,
    runs: int = 2000,
    seed: int = 0,
) -> np.ndarray:
    """Wall-clock seconds to finish ``work_seconds`` of training with exponential preemptions:
    one value per simulated run."""
    rng = np.random.default_rng(seed)
    out = np.empty(runs)
    for i in range(runs):
        done, clock = 0.0, 0.0
        next_failure = rng.exponential(mtbf_seconds)
        while done < work_seconds:
            segment = min(interval, work_seconds - done)
            need = segment + (save_seconds if done + segment < work_seconds else 0.0)
            if clock + need <= next_failure:
                clock += need
                done += segment
            else:  # preempted: the segment is lost, the machine comes back after a restart
                clock = next_failure + restart_seconds
                next_failure = clock + rng.exponential(mtbf_seconds)
        out[i] = clock
    return out


@dataclass(frozen=True)
class Choice:
    spot_usd: float
    on_demand_usd: float
    spot_hours: float
    on_demand_hours: float


def choose(
    work_hours: float,
    spot_per_hour: float,
    on_demand_per_hour: float,
    save_seconds: float,
    mtbf_hours: float,
    restart_seconds: float = 600.0,
) -> Choice:
    """Expected cost and time of one run on a preemptible machine (checkpoints at Young and
    Daly's interval, preemptions) and on demand (no preemptions, no checkpoints needed)."""
    m = mtbf_hours * 3600
    tau = young_daly(save_seconds, m)
    loss = overhead(tau, save_seconds, m, restart_seconds)
    hours = work_hours * (1 + loss)
    return Choice(hours * spot_per_hour, work_hours * on_demand_per_hour, hours, work_hours)


def resumed_equal(run, data_factory, at: int) -> tuple[list[float], list[float]]:
    """Train ``run`` straight through, and again stopped after ``at`` steps and resumed from the
    snapshot (a fresh process would load the same four parts from disk); returns both loss
    curves, which must be identical."""
    from lab.pretrain import train as T

    _, straight, _ = T.pretrain(run, data_factory())
    _, first, summary = T.pretrain(run, data_factory(), steps=at, snapshots=(at,))
    _, second, _ = T.pretrain(run, data_factory(), resume=summary["snapshots"][at])
    a = [r["train_loss"] for r in straight]
    b = [r["train_loss"] for r in first + second]
    return a, b
