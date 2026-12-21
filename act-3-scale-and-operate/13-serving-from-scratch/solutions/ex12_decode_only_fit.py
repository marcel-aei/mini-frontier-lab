"""Exercise 13.12: fit the step-time model only on decode steps, simulate the load x8 again, and
compare its error on the time to the first token with the full model's.

Without prefill steps the fit has nothing to learn the prefill's terms from: they come out as
zero, and every prefill looks free. The simulator then starts every request's first token one
prefill too early, so its time to the first token comes out too short, most of all at the 99th
percentile, where the long prompts are. A step-time model is only as good as the kinds of step
it has seen.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex12_decode_only_fit.py
"""

from __future__ import annotations

import numpy as np

from lab.serve import examples as X
from lab.serve import gpu as G
from lab.serve import sim
from lab.serve.steptime import fit


def ttft_errors(load: str = "x8") -> dict[str, tuple[float, float]]:
    """(error of the median, error of the 99th percentile) of the time to the first token."""
    rows = X.engine_steps()
    decode = [(s, t) for s, t, _ in rows if s.prefill_seqs == 0]
    models = {"full": X.engine_steptime(),
              "decode only": fit([s for s, _ in decode], [t for _, t in decode], name="decode only")}  # fmt: skip
    body, engine = X.load(load)
    settings = dict(body["settings"])
    share = settings.pop("share")
    reqs = G.load_requests(body["scale"], X.gpu("engine-steps")["config"]["vocab"])
    pool = body["pool_blocks"]
    e50, e99 = (np.percentile([d.ttft for d in engine.done], q) for q in (50, 99))
    out = {}
    for name, model in models.items():
        tr = sim.simulate(reqs, model, pool, G.BLOCK_SIZE, share=share, **settings)
        m50, m99 = (np.percentile([d.ttft for d in tr.done], q) for q in (50, 99))
        out[name] = ((m50 - e50) / e50, (m99 - e99) / e99)
    return out


if __name__ == "__main__":
    for name, (p50, p99) in ttft_errors().items():
        print(f"{name:12s} time to first token: median {p50:+.0%}, 99th percentile {p99:+.0%}")
    r = ttft_errors()
    assert r["decode only"][1] < r["full"][1]
