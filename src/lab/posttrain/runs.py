"""Every recorded CPU run of chapter 10, one experiment per lesson.

- ``sft-*``: distillation from the frontier agents of chapter 05, with and without rejection
  sampling, against cards labeled by the verifier in growing numbers (10.1, 10.2)
- ``lora-*``: the same distillation with adapters of rank 1 to 64, and rank 16 at two lower
  learning rates (10.3, 10.4)
- ``grpo``, ``grpo-s*``: GRPO from the distilled model on fresh cards; ``ppo``: the same
  samples, one per card, with a learned critic instead of the group (10.5)
- ``grpo-*``: one change to the recipe each (10.6, 10.7)
- ``hack-*``: GRPO against weakened checks (10.8); ``sft-report``: the distillation with a
  report after every action, and from it ``grpo-report`` (the verifier, which reads only the
  action), ``report-penalty`` (the verifier minus a point for a report the action does not
  back), ``hack-story`` (a check that believes the report) and ``hack-story-cost`` (the same
  check, and every write costs half a point); three seeds each but ``hack-story`` (10.9)
- ``grpo-stale*``: samples from a policy several updates behind, with and without the
  importance ratio to it (10.10)
"""

from __future__ import annotations

from dataclasses import replace

from lab.posttrain.train import GRPORun, SFTRun

SFT_STEPS = 600
GRPO_STEPS = 400
START = "sft-anthropic"  # the distilled model every GRPO run starts from


def plan() -> dict[str, SFTRun | GRPORun]:
    raise NotImplementedError
