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
    runs: list[SFTRun | GRPORun] = []
    for provider in ("anthropic", "openai", "gemini"):
        runs.append(SFTRun(f"sft-{provider}", f"demos:{provider}", steps=SFT_STEPS,
                           save_weights=provider == "anthropic"))  # fmt: skip
    runs.append(SFTRun("sft-gemini-right", "demos:gemini:right", steps=SFT_STEPS))
    for n in (600, 2400, 9600):
        runs.append(SFTRun(f"sft-oracle-{n}", f"oracle:{n}", steps=SFT_STEPS))
    for r in (1, 4, 16, 64):
        runs.append(SFTRun(f"lora-r{r}", "demos:anthropic", steps=SFT_STEPS, lr=2e-3,
                           lora_rank=r, lora_alpha=2.0 * r))  # fmt: skip
    for lr in (3e-4, 1e-3):  # rank 16 at lower rates: how much of the forgetting is the rate
        runs.append(SFTRun(f"lora-r16-lr{lr:g}", "demos:anthropic", steps=SFT_STEPS, lr=lr,
                           lora_rank=16, lora_alpha=32.0))  # fmt: skip
    base = GRPORun("grpo", START, steps=GRPO_STEPS, save_weights=True)
    runs += [base, replace(base, name="grpo-s1", seed=1, save_weights=False),
             replace(base, name="grpo-s2", seed=2, save_weights=False)]  # fmt: skip
    variants = {
        "grpo-nostd": {"std_norm": False},
        "grpo-token": {"aggregate": "token"},
        "grpo-constant": {"aggregate": "constant"},
        "grpo-dynamic": {"dynamic": True},
        "grpo-kl": {"beta": 0.04},
        "grpo-epochs4": {"epochs": 4},
        "grpo-stale4": {"staleness": 4},
        "grpo-stale16": {"staleness": 16},
        "grpo-stale16-naive": {"staleness": 16, "correct": False},
        "hack-kind": {"reward": "kind"},
        "hack-acts": {"reward": "acts"},
    }
    # PPO: the same 128 samples per step, one per card, and a learned critic as the baseline
    runs.append(replace(base, name="ppo", baseline="critic", prompts=128, group=1,
                        save_weights=False))  # fmt: skip
    for name, change in variants.items():
        runs.append(replace(base, name=name, save_weights=False, **change))
    # reports: the answer says what it did after doing it; the checks either read the state or
    # believe the report
    runs.append(SFTRun("sft-report", "demos:anthropic", steps=SFT_STEPS, report=True,
                       save_weights=True))  # fmt: skip
    report = replace(base, name="grpo-report", init="sft-report", report=True, save_weights=False)
    runs.append(replace(report, name="hack-story", reward="story"))
    for seed in range(3):
        tag = f"-s{seed}" if seed else ""
        runs.append(replace(report, name=f"grpo-report{tag}", seed=seed))
        runs.append(replace(report, name=f"report-penalty{tag}", penalty=1.0, seed=seed))
        runs.append(replace(report, name=f"hack-story-cost{tag}", reward="story-cost", seed=seed))
    return {r.name: r for r in runs}
