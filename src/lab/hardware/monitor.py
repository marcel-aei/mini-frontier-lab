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
    raise NotImplementedError


def mfu(
    flops_per_token: float, tokens_per_step: int, seconds_per_step: float, peak_flops: float
) -> float:
    """Model FLOPs utilization: the training FLOPs a step needs (``6 N`` per token plus attention)
    over what the GPUs could do in its time."""
    raise NotImplementedError


def step_seconds(rows: list[dict]) -> list[tuple[int, float]]:
    """Each step's duration from a log with cumulative ``seconds``."""
    raise NotImplementedError
