"""14.17 · Build session: formats, drafts and the price of a token.

The branch ``stage/14-inference-efficiency`` builds ``lab.infer`` in five commits. Check it out
with ``make stage CHAPTER=14``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures; the GPU runs and the recorded simulations. Red
   tests.
2. Formats: rounding with a scale per group, FP8, calibrated rounding (GPTQ), packed integers,
   and the checkpoint in the layout a production engine reads.
3. Speculative decoding: drafts that copy, count or run a model, the acceptance test that keeps
   the model's distribution, and the expected tokens per step.
4. The engine's step time: a floor for a step that reads a prompt with and without recorded
   graphs, chapter 13's simulator on top of it, and two GPUs that split prompts and tokens.
5. The production engine's driver, the GPU plan, the readout of the recordings and the price of a
   token. The checkpoint is green.

This script is the acceptance run at the end: the formats on a layer with outliers, a speculative
decoder against plain decoding, the simulator against the engine, and the table the decision
rests on.

    uv run python act-3-scale-and-operate/14-inference-efficiency/lessons/17-build-the-efficiency-toolkit.py

Everything runs on a CPU from the recordings. The GPU measurements need the workflow *Train on
GPU* with the plan ``ie-bench`` (`docs/gpu-providers.md`); the simulations are recorded again
with ``uv run python scripts/simulate_chapter14.py``.

Exercise: ``lab.infer.speculate.check`` accepts a guess with the probability min(1, p/q). Predict,
before running anything, what happens to the text and to the tokens per step if it accepted every
guess to which the model gives a probability above 0.1, and which test turns red. Then change
``check`` and run ``tests/test_infer.py``.
"""

from __future__ import annotations

import torch

from lab.core.stats import share
from lab.evals.stats import paired_bootstrap
from lab.infer import costs, quant
from lab.infer import examples as X
from lab.infer import speculate as S
from lab.infer.quant import Scheme
from lab.model.gpt import GPT, GPTConfig

FORMATS = ("bf16", "fp8", "int8", "int4-gptq")
LOADS = {"h100": (8, 32, 64, 128), "l40s": (8, 32, 64)}


def show_formats() -> None:
    print("Step 2: a layer with one large weight per row and correlated inputs\n")
    g = torch.Generator().manual_seed(0)
    w = torch.randn(64, 256, generator=g)
    w[:, 5] *= 10
    x = torch.randn(4000, 32, generator=g) @ torch.randn(32, 256, generator=g)
    hessian = x.T @ x / len(x)
    schemes = [
        Scheme("INT8, scale per row", 8, 0),
        Scheme("FP8", method="fp8"),
        Scheme("INT4, scale per row", 4, 0),
        Scheme("INT4, groups of 128", 4, 128),
        Scheme("INT4, groups of 128, calibrated", 4, 128, "gptq"),
    ]
    print(f"  {'':32s} weights  output")
    for scheme in schemes:
        w_hat = quant.rounded(w, scheme, hessian)
        print(f"  {scheme.name:32s} {quant.relative_error(w, w_hat):7.4f} "
              f"{quant.output_error(w, w_hat, hessian):7.4f}")  # fmt: skip


def show_drafts() -> None:
    print("\nStep 3: speculative decoding against plain decoding, without sampling\n")
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab=64, d_model=48, n_layers=2, n_heads=4, n_kv_heads=2, max_seq=256))
    model.eval()
    prompt = list(range(12)) * 2
    plain = S.decode(model, None, prompt, 48, 0, 0.0)
    for name, draft in (("copying", S.NgramDraft(3, 1)), ("the model itself", S.ModelDraft(model))):
        run = S.decode(model, draft, prompt, 48, 3, 0.0)
        print(f"  {name:17s} same text: {run.tokens == plain.tokens}, "
              f"{len(run.tokens) / run.steps:.2f} tokens per step")  # fmt: skip


def show_simulator() -> None:
    print("\nStep 4: the production engine, and the simulator fitted on its single steps\n")
    print("               tokens per second   time per token (ms)   prompt cached (%)")
    for card, scales in LOADS.items():
        for x in scales:
            pair = X.compare(card, x)
            cells = "   ".join(
                f"{pair[k][0]:8.1f} {pair[k][1]:8.1f}" for k in ("tokens/s", "tpot p50", "cached %")
            )
            print(f"  {card} x{x:<4d} {cells}")


def show_decision() -> None:
    print("\nStep 5: reliability per format, and the price of a token at the objectives\n")
    for fmt in FORMATS:
        outcomes = X.trials(fmt)
        n = sum(map(len, outcomes.values()))
        line = f"  {fmt:10s} pass@1 {share(sum(map(sum, outcomes.values())), n)}"
        if fmt != "bf16":
            diff = paired_bootstrap(X.pass_k(outcomes, 8), X.pass_k(X.trials(), 8))
            line += "; pass^8 against bf16 {:+.1f} points ({:+.1f} to {:+.1f})".format(
                *(100 * d for d in diff)
            )
        print(line)
    hour = costs.peak_hour()
    print(f"\n  API: {hour.api_usd / hour.reply_tokens * 1e6:.2f} USD per million reply tokens")
    for card, scales in LOADS.items():
        for x in scales:
            r = X.reports(f"load-bf16-{x}", card)
            if all(r[c].holds(0.99) for c in ("chat", "agent", "batch")):
                price = f"{costs.usd_per_million(card, x, hour):.3f} USD per million (calculation)"
            else:
                price = "misses an objective, so no price"
            print(f"  {card} x{x:<4d} {price}")
        print(f"  {card} cheaper than the API from x{costs.break_even(card, hour.api_usd):.1f}, with "
              f"chat and tickets alone from x{costs.break_even(card, hour.open_usd):.0f}")  # fmt: skip


if __name__ == "__main__":
    show_formats()
    show_drafts()
    show_simulator()
    show_decision()
