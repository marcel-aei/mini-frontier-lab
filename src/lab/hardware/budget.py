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

from lab.core.cost import machine_price

MACHINE = ("gpu-h100-sxm/1gpu-16vcpu-200gb", "nebius")  # the machine of chapter 10's runs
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
        return self.sft_seconds + self.grpo_seconds

    @property
    def usd(self) -> float:
        return self.seconds / 3600 * self.usd_per_hour

    @property
    def sampling_share(self) -> float:
        return self.sample_seconds / (self.sample_seconds + self.update_seconds)


def retraining() -> Retraining:
    from lab.posttrain import examples as PE

    sft = PE.training_run(PE.TRAINING["distilled"][0])
    grpo = PE.training_run(PE.TRAINING["GRPO"][0])
    sample, update = PE.sampling_share(PE.TRAINING["GRPO"][0])
    price = machine_price(*MACHINE, spot=False)
    return Retraining(sft["seconds"], grpo["seconds"], sample, update, price)


def weekly(r: Retraining, weeks: int, policy: str = "from-scratch") -> list[float]:
    """USD of the retraining in each of ``weeks`` weeks (a calculation: GRPO's seconds per task
    as recorded, SFT once per retraining)."""
    per_task = r.grpo_seconds / GRPO_TASKS
    out = []
    for week in range(1, weeks + 1):
        tasks = (
            GRPO_TASKS + week * NEW_TASKS_PER_WEEK
            if policy == "from-scratch"
            else NEW_TASKS_PER_WEEK
        )
        seconds = (r.sft_seconds if policy == "from-scratch" else 0.0) + tasks * per_task
        out.append(seconds / 3600 * r.usd_per_hour)
    return out


def flop_seconds(flops: float, peak_flops: float) -> float:
    """The time the arithmetic alone would take at the matrix units' peak."""
    return flops / peak_flops
