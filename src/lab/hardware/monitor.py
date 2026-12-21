"""Watching a training run: the numbers a lab looks at while it runs, and when to raise an alarm.

A run that costs money per hour should not fail silently. Four signals cover most failures:

- **loss not finite**: an overflow; the run is lost from here on.
- **loss spike**: the loss jumps above its recent average by more than ``k`` standard deviations
  of its recent noise; often followed by a recovery, sometimes by divergence.
- **gradient-norm spike**: the norm exceeds ``m`` times its recent median, which often comes a
  few steps before a loss spike.
- **slow steps**: a step takes more than ``r`` times the median step time (a straggling GPU, a
  stalled data loader, a preempted neighbour); and the MFU, the share of the GPU's peak FLOPs
  that the run achieves, says how much of the money buys arithmetic.

``watch`` runs the rules over a recorded log, step by step, as they would have run live.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from statistics import median


@dataclass(frozen=True)
class Alert:
    step: int
    kind: str
    value: float
    threshold: float


@dataclass(frozen=True)
class Rules:
    window: int = 50  # steps of history for averages and medians
    warmup: int = 100  # no alarms before this step: the loss falls fast at the start
    loss_sigmas: float = 6.0
    grad_factor: float = 5.0
    slow_factor: float = 3.0


def watch(rows: list[dict], rules: Rules = Rules()) -> list[Alert]:
    """Alerts over a training log with ``step``, ``train_loss``, and where recorded ``grad_norm``
    and ``seconds`` (cumulative)."""
    alerts: list[Alert] = []
    losses: deque[float] = deque(maxlen=rules.window)
    norms: deque[float] = deque(maxlen=rules.window)
    times: deque[float] = deque(maxlen=rules.window)
    last = None  # (step, cumulative seconds, evaluated) of the previous row with a time
    for r in rows:
        step, loss = r["step"], r["train_loss"]
        if not math.isfinite(loss):
            alerts.append(Alert(step, "loss not finite", loss, math.inf))
            break
        live = step > rules.warmup and len(losses) == rules.window
        if live:
            mean = sum(losses) / len(losses)
            sd = math.sqrt(sum((x - mean) ** 2 for x in losses) / (len(losses) - 1))
            if loss > mean + rules.loss_sigmas * sd:
                alerts.append(Alert(step, "loss spike", loss, mean + rules.loss_sigmas * sd))
            if "grad_norm" in r and r["grad_norm"] > rules.grad_factor * median(norms):
                alerts.append(
                    Alert(
                        step,
                        "gradient-norm spike",
                        r["grad_norm"],
                        rules.grad_factor * median(norms),
                    )
                )
        # A step's time is only comparable when the previous row is the step before it, and when
        # that row did not end with an evaluation (``val_bpb``), whose time the next step carries.
        if "seconds" in r and last is not None and step == last[0] + 1 and not last[2]:
            dt = r["seconds"] - last[1]
            if live and len(times) == rules.window and dt > rules.slow_factor * median(times):
                alerts.append(Alert(step, "slow step", dt, rules.slow_factor * median(times)))
            times.append(dt)
        if "seconds" in r:
            last = (step, r["seconds"], "val_bpb" in r)
        losses.append(loss)
        if "grad_norm" in r:
            norms.append(r["grad_norm"])
    return alerts


def mfu(
    flops_per_token: float, tokens_per_step: int, seconds_per_step: float, peak_flops: float
) -> float:
    """Model FLOPs utilization: the training FLOPs a step needs (``6 N`` per token plus attention)
    over what the GPUs could do in its time."""
    return flops_per_token * tokens_per_step / seconds_per_step / peak_flops


def step_seconds(rows: list[dict]) -> list[tuple[int, float]]:
    """Each step's duration from a log with cumulative ``seconds``."""
    out, last = [], None
    for r in rows:
        if "seconds" in r:
            if last is not None and r["step"] == last[0] + 1:
                out.append((r["step"], r["seconds"] - last[1]))
            last = (r["step"], r["seconds"])
    return out
