"""What one retraining of the customer's model costs, from chapter 10's recorded GPU runs.

Chapter 10 trained the customer's model in two runs on one H100: LoRA SFT on the teachers'
episodes, then GRPO on 240 tasks of other customers (60 steps of 4 tasks, 8 episodes each).
Their logs keep the seconds of every step, and for GRPO the seconds spent sampling episodes and
the seconds spent updating the weights. The flywheel of chapter 06 brings new tasks every week
(``lab.handover``: four new cases of 24 tasks from the pilot week). ``retraining`` reads the
records; ``weekly`` turns them into a cost per week under two policies, a calculation:
``from-scratch`` trains GRPO on every task collected so far, ``continue`` trains only on the
week's new tasks, from last week's model.
"""

from __future__ import annotations

from dataclasses import dataclass

from lab.core.cost import H100_X1, machine_price

MACHINE = H100_X1  # the machine of chapter 10's runs
GRPO_TASKS = 240  # 60 steps of 4 tasks
NEW_TASKS_PER_WEEK = 96  # the flywheel's four new cases of 24 tasks (lab.handover.flywheel)


@dataclass(frozen=True)
class Retraining:
    sft_seconds: float  # the whole SFT run: loading, 300 steps, saving
    grpo_seconds: float
    sample_seconds: float  # inside GRPO: generating the episodes
    update_seconds: float  # inside GRPO: the gradient steps
    usd_per_hour: float

    @property
    def seconds(self) -> float:
        raise NotImplementedError

    @property
    def usd(self) -> float:
        raise NotImplementedError

    @property
    def sampling_share(self) -> float:
        raise NotImplementedError


def retraining() -> Retraining:
    raise NotImplementedError


def weekly(r: Retraining, weeks: int, policy: str = "from-scratch") -> list[float]:
    """USD of the retraining in each of ``weeks`` weeks (a calculation: GRPO's seconds per task
    as recorded, SFT once per retraining)."""
    raise NotImplementedError


def flop_seconds(flops: float, peak_flops: float) -> float:
    """The time the arithmetic alone would take at the matrix units' peak."""
    raise NotImplementedError
