"""Every recorded CPU run of chapter 10, one experiment per lesson.

- ``sft-*``: distillation from the frontier agents of chapter 05, with and without rejection
  sampling, against cards labeled by the verifier in growing numbers (10.1)
- ``lora-*``: the same distillation with adapters of rank 1 to 64, and rank 16 at two lower
  learning rates (10.2)
- ``grpo``, ``grpo-s*``: GRPO from the distilled model on fresh cards; ``ppo``: the same
  samples, one per card, with a learned critic instead of the group (10.3)
- ``grpo-*``: one change to the recipe each (10.4)
- ``hack-*``: GRPO against weakened checks (10.5)
- ``grpo-stale*``: samples from a policy several updates behind, with and without the
  importance ratio to it (10.6)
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
    return {r.name: r for r in runs}
