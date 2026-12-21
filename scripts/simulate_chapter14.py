"""Records the simulations of chapter 14's lessons in ``data/fixtures/14/sim.json``.

Chapter 13's simulator with the production engine's step times (``lab.infer.steptime``), fitted on
the measured grid of one card and one format. Every run serves the same five minutes of the peak
hour as the GPU's load parts (``lab.infer.gpu.load_requests``), so that the simulated loads can be
compared with the measured ones (lesson 14.14); the other loads fill the gaps between them
(lesson 14.16). ``split`` and ``pair`` serve one load on two GPUs, one for the prompts and one
for the tokens, or half of the conversations each (lesson 14.15, a calculation).

The runs take a few CPU minutes, too long for a notebook. Recorded again whenever the GPU run is:

    uv run python scripts/simulate_chapter14.py
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

from lab.infer import disagg, gpu, steptime
from lab.infer import examples as X
from lab.serve import sim
from lab.serve.engine import Trace
from lab.serve.examples import OBJECTIVES

OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "14" / "sim.json"
SCALES = {"h100": (8, 16, 32, 48, 64, 80, 96, 128), "l40s": (8, 16, 24, 32, 40, 48, 64)}
FORMAT_SCALES = (32, 40, 48, 64)
TWO_GPUS = (64, 128, 192)


def runs() -> list[dict]:
    out = [{"name": f"{c}-bf16-x{s}", "card": c, "format": "bf16", "scale": s}
           for c, scales in SCALES.items() for s in scales]  # fmt: skip
    out += [{"name": f"l40s-{f}-x{s}", "card": "l40s", "format": f, "scale": s}
            for f in ("fp8", "int4") for s in FORMAT_SCALES]  # fmt: skip
    out += [{"name": f"{kind}-x{s}", "card": "h100", "format": "bf16", "scale": s, "gpus": kind}
            for s in TWO_GPUS for kind in ("split", "pair")]  # fmt: skip
    return out


def simulate(spec: dict) -> tuple[dict, dict, float]:
    began, card, kind = time.perf_counter(), spec["card"], spec.get("gpus")
    model = X.steptime(spec["format"], card)
    engine = X.gpu("speed-bf16", card)["engine"]
    requests = gpu.load_requests(spec["scale"])
    if kind == "split":
        trace, first, second = disagg.split_engine(requests, model, engine)
        busy = [first.busy_seconds, second.busy_seconds]
    elif kind == "pair":
        parts = [steptime.simulate(half, model, engine) for half in disagg.halves(requests)]
        busy = [sum(s.seconds for s in t.steps) for t in parts]
        trace = Trace([d for t in parts for d in t.done], [s for t in parts for s in t.steps])
    else:
        trace = steptime.simulate(requests, model, engine)
        busy = [sum(s.seconds for s in trace.steps)]
    window = tuple(3600 * h for h in gpu.WINDOW)
    summary = sim.summary(trace, OBJECTIVES, window)
    summary.pop("bins")
    wall = summary["end"] - min(d.arrival for d in trace.done)
    summary["output_tokens"] = sum(d.output for d in trace.done)
    return (spec, {**spec, "wall_seconds": wall, "busy_share": [b / wall for b in busy],
                   "summary": summary}, time.perf_counter() - began)  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    out = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for spec, body, seconds in pool.map(simulate, runs()):
            out[spec["name"]] = body
            print(f"{spec['name']:16s} {seconds:5.1f} s CPU, "
                  f"{body['summary']['requests']} requests", flush=True)  # fmt: skip
    models = {f"{c}-{f}": asdict(X.steptime(f, c)) for c, f in
              sorted({(r["card"], r["format"]) for r in runs()})}  # fmt: skip
    body = {"source": "step times fitted on the speed parts of data/fixtures/14/gpu",
            "window_hours": gpu.WINDOW, "seed": gpu.LOAD_SEED, "models": models, "runs": out}  # fmt: skip
    OUT.write_text(json.dumps(body, separators=(",", ":")) + "\n")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
