"""Exercise 13.7: at the largest simulated load, how many prefill tokens per preemption did the
lab's engine compute again, and how many decode steps do they cost?

The recomputed prefill tokens are the prefill tokens computed less the prompt tokens that were
neither cached nor computed before; divided by the preemptions they give the tokens one
preemption costs. The fitted step-time model prices them as a prefill on its own, and a decode
step at the run's largest batch and the customer's mean length as the unit. The numbers are in
the printout; the point is the ratio: a preemption costs about a tenth of a decode step of the whole
batch, so it is cheap while it is rare and adds up only when every step has one.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex07_recompute.py
"""

from __future__ import annotations

from lab.serve import examples as X
from lab.serve.engine import StepShape
from lab.serve.steptime import StepTime


def recompute_cost() -> dict:
    sims = X.simulations()
    scale = max(r["scale"] for n, r in sims["runs"].items() if n.startswith("engine-x"))
    m = X.run_summary(f"engine-x{scale}")
    redo = m["prefill_tokens"] - (m["prompt_tokens"] - m["cached_tokens"])
    per = redo / max(m["preemptions"], 1)
    model = StepTime(**sims["models"]["engine"])
    n = round(per)
    prefill = model.seconds(StepShape(n, 1, n * (n + 1) // 2, 0, 0))
    batch, context = m["max_running"], 3148  # the customer's mean length (lesson 13.6)
    decode = model.seconds(StepShape(0, 0, 0, batch, batch * context))
    return {"scale": scale, "preemptions": m["preemptions"], "tokens_per_preemption": per,
            "prefill_seconds": prefill, "decode_seconds": decode, "decode_steps": prefill / decode}  # fmt: skip


if __name__ == "__main__":
    r = recompute_cost()
    print(
        f"x{r['scale']}: {r['preemptions']:,} preemptions, {r['tokens_per_preemption']:,.0f} tokens computed again each"
    )
    print(
        f"as a prefill: {r['prefill_seconds'] * 1000:.1f} ms; one decode step of the largest batch: {r['decode_seconds'] * 1000:.1f} ms"
    )
    print(f"one preemption costs {r['decode_steps']:.1f} decode steps")
    assert r["preemptions"] == 0 or r["tokens_per_preemption"] > 0
    assert r["decode_seconds"] > 0
