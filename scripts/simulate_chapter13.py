"""Records the simulations of chapter 13's lessons in ``data/fixtures/13/sim.json``.

The simulator (``lab.serve.sim``) runs the engine's scheduler with a step-time model in place
of the GPU. The models are fitted on the steps measured on the H100 (``lab.serve.examples``):
the lab's engine with chapter 09's model (fitted on the steps it took while serving, lesson
13.13), and the customer's model, Qwen3.5-2B. Each run serves
the peak hour of the customer's working day (10:00 to 11:00) at a multiple of the customer's
load, on the H100 and, with the customer's model's step times carried over (a calculation,
``lab.serve.steptime.transfer``), on an L4; its summary (``lab.serve.sim.summary``) holds each class's report against the objectives
of lesson 13.2, the work the GPU did, and the batch, cache and queue minute by minute.

The runs take a few CPU minutes at the largest loads, too long for a notebook, so the lessons
read them from the recording. Recorded again whenever the GPU run is:

    uv run python scripts/simulate_chapter13.py
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from lab.hardware import roofline, specs
from lab.serve import examples as X
from lab.serve import kv, sim, traffic
from lab.serve.gpu import BLOCK_SIZE, SETTINGS
from lab.serve.steptime import StepTime, transfer

OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "13" / "sim.json"
WINDOW = (10.0, 11.0)  # the peak hour (lab.serve.traffic.PROFILE), in hours from midnight
SCALES = (1, 2, 4, 8, 16, 32, 48, 64, 96)
ENGINE_SCALES = (1, 2, 4, 8, 12, 16, 24)  # the lab's engine runs out of cache from x16 on
SCALES_L4 = (1, 2, 4, 8, 16)
KEEP = {"qwen-x8"}  # runs whose every request is recorded (lessons 13.9 and 13.10)


H100, L4 = specs.ACCELERATORS["H100 80GB"], specs.ACCELERATORS["L4"]


def models() -> dict[str, StepTime]:
    """The step-time models: fitted on the H100, and the customer's carried over to the L4."""
    qwen = X.qwen_steptime()
    return {"engine": X.running_steptime(), "qwen": qwen,
            "qwen-l4": transfer(qwen, roofline.qwen35_2b(), H100, L4)}  # fmt: skip


def pools() -> dict[str, dict]:
    """The paged pool of each model: the engine's as the GPU run allotted it, the customer's
    model's from its shape (``lab.serve.kv.pool``)."""
    out = {"engine": {"num_blocks": X.gpu("engine-steps")["pool_blocks"], "state_blocks": 0}}
    for name, acc in (("qwen", H100), ("qwen-l4", L4)):
        blocks, state = kv.pool(acc, roofline.qwen35_2b(), BLOCK_SIZE)
        out[name] = {"num_blocks": blocks, "state_blocks": state}
    return out


def runs() -> list[dict]:
    """Every run: a model, a load and the scheduler's settings."""
    out = []
    out += [{"name": f"engine-x{s}", "model": "engine", "scale": s} for s in ENGINE_SCALES]
    out += [{"name": f"qwen-x{s}", "model": "qwen", "scale": s} for s in SCALES]
    out += [{"name": f"qwen-l4-x{s}", "model": "qwen-l4", "scale": s} for s in SCALES_L4]
    out.append({"name": "qwen-x8-no-prefix", "model": "qwen", "scale": 8, "share": False})
    for s in (8, 16, 32):  # lesson 13.13: who goes first when the classes share the GPU
        out.append({"name": f"qwen-x{s}-fifo", "model": "qwen", "scale": s, "fifo": True})
        out.append({"name": f"qwen-x{s}-interactive", "model": "qwen", "scale": s,
                    "classes": ["chat", "agent"]})  # fmt: skip
    return out


def simulate(spec: dict, models: dict, pool: dict) -> dict:
    classes = tuple(spec.get("classes", traffic.CLASSES))
    reqs = traffic.day(seed=0, scale=spec["scale"], hours=WINDOW, classes=classes)
    if spec.get("fifo"):
        reqs = [replace(r, priority=0) for r in reqs]
    settings = {**SETTINGS, "share": spec.get("share", SETTINGS["share"])}
    share = settings.pop("share")
    trace = sim.simulate(reqs, models[spec["model"]], pool[spec["model"]]["num_blocks"], BLOCK_SIZE,
                         share=share, state_blocks=pool[spec["model"]]["state_blocks"], **settings)  # fmt: skip
    window = (WINDOW[0] * 3600, WINDOW[1] * 3600)
    body = {**spec, "settings": {**settings, "share": share},
            "summary": sim.summary(trace, X.OBJECTIVES, window)}  # fmt: skip
    if spec["name"] in KEEP:
        body["trace"] = {"done": trace.to_dict()["done"]}
    return body


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated run names (default: all)")
    args = ap.parse_args()
    fitted, pool = models(), pools()
    old = json.loads(OUT.read_text())["runs"] if OUT.exists() and args.only else {}
    only = set(filter(None, args.only.split(",")))
    out = dict(old)
    for spec in runs():
        if only and spec["name"] not in only:
            continue
        t0 = time.perf_counter()
        out[spec["name"]] = simulate(spec, fitted, pool)
        s = out[spec["name"]]["summary"]
        print(f"{spec['name']:24s} {time.perf_counter() - t0:6.1f} s CPU  requests {s['requests']:6d}  "
              f"preemptions {s['preemptions']:5d}  max running {s['max_running']:4d}", flush=True)  # fmt: skip
    body = {"source": f"step times fitted on {X._runs()[-1].name}", "window_hours": WINDOW,
            "block_size": BLOCK_SIZE, "pools": pool,
            "models": {k: asdict(m) for k, m in fitted.items()}, "runs": out}  # fmt: skip
    OUT.write_text(json.dumps(body, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
