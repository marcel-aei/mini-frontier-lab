"""Every recorded CPU run of chapter 10, one experiment per lesson.

- ``sft-*``: distillation from the frontier agents of chapter 05, with and without rejection
  sampling, against cards labeled by the verifier in growing numbers (10.1)
- ``lora-*``: the same distillation with adapters of rank 1 to 64 (10.2)
- ``grpo``, ``grpo-s*``: GRPO from the distilled model on fresh cards (10.3)
- ``grpo-*``: one change to the recipe each (10.4)
- ``hack-*``: GRPO against weakened checks (10.5)
- ``dpo-*``: DPO from the GRPO model on pairs ranked by the model spec (10.8)
- ``grpo-stale*``: samples from a policy several updates behind, with and without the
  importance ratio to it (10.6)
"""

from __future__ import annotations

from dataclasses import replace

from lab.posttrain.train import DPORun, GRPORun, SFTRun

SFT_STEPS = 600
GRPO_STEPS = 400
START = "sft-anthropic"  # the distilled model every GRPO run starts from


def plan() -> dict[str, SFTRun | GRPORun | DPORun]:
    runs: list[SFTRun | GRPORun | DPORun] = []
    for provider in ("anthropic", "openai", "gemini"):
        runs.append(SFTRun(f"sft-{provider}", f"demos:{provider}", steps=SFT_STEPS,
                           save_weights=provider == "anthropic"))  # fmt: skip
    runs.append(SFTRun("sft-gemini-right", "demos:gemini:right", steps=SFT_STEPS))
    for n in (600, 2400, 9600):
        runs.append(SFTRun(f"sft-oracle-{n}", f"oracle:{n}", steps=SFT_STEPS))
    for r in (1, 4, 16, 64):
        runs.append(SFTRun(f"lora-r{r}", "demos:anthropic", steps=SFT_STEPS, lr=2e-3,
                           lora_rank=r, lora_alpha=2.0 * r))  # fmt: skip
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
    for name, change in variants.items():
        runs.append(replace(base, name=name, save_weights=False, **change))
    for beta in (0.1, 1.0):
        runs.append(DPORun(f"dpo-b{beta:g}", "grpo", beta=beta))
    return {r.name: r for r in runs}
