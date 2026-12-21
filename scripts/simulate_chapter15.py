"""Records the simulated fleets of chapter 15 in ``data/fixtures/15/sim.json``.

The customer's morning at ``SCALE`` times its load: at nine the requests more than double, and one
L40S is no longer enough. The fleet (``lab.ops.fleet``) follows one of four signals with several
targets each (lesson 15.8). ``START_SECONDS`` is how long a replica takes from the order to its first
token. The runs take a few CPU minutes, too long for a notebook:

    uv run python scripts/simulate_chapter15.py
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from lab.infer import examples as X
from lab.ops import fleet
from lab.ops.pod.scaler import Scaler
from lab.serve import slo, traffic
from lab.serve.examples import OBJECTIVES

OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "15" / "sim.json"
SCALE, SEED, WINDOW, MOST = 64, 15, (8.85, 8.85 + 2000 / 3600), 3
START_SECONDS = 658.0  # measured: a start from no GPU node (run k8s-bringup, lesson 15.3)
TARGETS = {"gpu": (0.5, 0.7, 0.8, 0.9, 0.95), "waiting": (1, 3, 10, 30),
           "cache": (0.02, 0.05, 0.2, 0.5), "open": (15, 25, 35, 50, 80)}  # fmt: skip


def runs() -> list[dict]:
    out = [{"signal": s, "target": t, "least": 1} for s, ts in TARGETS.items() for t in ts]
    out += [{"signal": "open", "target": 1e9, "least": n} for n in (1, 2, 3)]  # a fixed size
    return out


def simulate(spec: dict) -> dict:
    model, engine = X.steptime("bf16", "l40s"), X.gpu("speed-bf16", "l40s")["engine"]
    asked = traffic.day(SEED, SCALE, WINDOW)
    r = fleet.run(asked, model, engine, Scaler(spec["target"], spec["least"], MOST), spec["signal"],
                  START_SECONDS)  # fmt: skip
    reports = slo.check(r.done, OBJECTIVES)
    keys = r.looks[0].keys()
    return {**spec, "requests": len(r.done),
            "reports": {c: {"n": v.n, "met": v.met, "p99": v.p99} for c, v in reports.items()},
            "gpu_hours": r.gpu_seconds(WINDOW[1] * 3600) / 3600,
            "ordered": [[x.ordered, x.ready, x.gone] for x in r.replicas],
            "looks": {k: [round(x[k], 4) for x in r.looks] for k in keys}}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    began, out = time.time(), {}
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(simulate, s): i for i, s in enumerate(runs())}
        for job in as_completed(jobs):
            out[jobs[job]] = r = job.result()
            print(f"{r['signal']:8s} {r['target']:<8g} least {r['least']}: "
                  + ", ".join(f"{c} {100 * v['met'] / v['n']:.1f}%" for c, v in r["reports"].items())
                  + f", {r['gpu_hours']:.2f} GPU hours, {time.time() - began:.0f} s", flush=True)  # fmt: skip
    body = {"synthetic": True, "scale": SCALE, "seed": SEED, "window": WINDOW, "most": MOST,
            "start_seconds": START_SECONDS, "runs": [out[i] for i in sorted(out)]}  # fmt: skip
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(body, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
