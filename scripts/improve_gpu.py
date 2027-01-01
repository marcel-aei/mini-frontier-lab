"""Chapter 16's GPU runs (``lab.improve.gpu``) on one GPU.

Started on a machine by the workflow *Train on GPU*; every part writes one JSON file to ``--out``
and the bucket, and *collect* brings them to ``data/fixtures/16/gpu/<run id>``. As in chapter 14,
each part is a process of its own, and a part that fails is recorded and the run goes on.

    python scripts/improve_gpu.py si-probe --out /out --data /data

``--standin`` plays every part on a CPU with a perfect stand-in for the model: it tests the parts,
the files and the verdicts before a machine is paid for.
"""

from __future__ import annotations

import argparse
import asyncio
import faulthandler
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hardware_gpu import Out  # noqa: E402

from lab.improve import episodes as P  # noqa: E402
from lab.improve import gpu as G  # noqa: E402
from lab.improve import tasks as T  # noqa: E402

KIND = "chapter 16 GPU measurement"


def work(part: str, args) -> dict:
    models = Path(args.data) / "models"
    if part == "environment":
        if args.standin:
            return {"model": "stand-in"}
        from inference_gpu import environment_part

        return environment_part(False)
    if part == "checkpoint":
        return {"bytes": 0} if args.standin else checkpoint(models)
    if part == "serve":
        return serve(models, args)
    suite = part in G.SUITE
    variant = (G.SUITE if suite else G.PROBE)[part]
    if suite:
        from lab.evals import examples as E

        tasks, trials = E.tasks(), G.SUITE_TRIALS
    else:
        tasks, trials = [T.check_visible(t) for t in T.dev()], G.TRIALS
    if args.standin:
        from lab.improve.standin import Oracle

        return P.evaluate(lambda seed: Oracle(tasks[(seed - 1) % len(tasks)]), tasks, variant, 1)
    return on_engine(models, tasks, variant, trials)


def checkpoint(models: Path) -> dict:
    """The customer's model in the form the engine loads (chapter 14)."""
    from inference_gpu import fetch

    from lab.infer import checkpoint as K
    from lab.infer import gpu as I

    path = K.derive(fetch(I.MODEL), models / "bf16", mtp_from=fetch(I.BASE))
    return {"model": I.MODEL, "revision": I.REVISION[I.MODEL], "bytes": (path / K.WEIGHTS).stat().st_size}  # fmt: skip


def serve(models: Path, args) -> dict:
    """Answer the orders in the run's folder (``lab.improve.mailbox``)."""
    from lab.improve import mailbox as M

    box = M.Mailbox(args.remote or args.out)
    seconds = args.max_seconds or 3600.0
    if args.standin:
        from lab.improve.standin import Careless

        return M.serve(
            box, lambda seed, task, v: Careless(task, variant=v, seed=seed), seconds, poll=0.2
        )
    return with_engine(models, lambda make: M.serve(box, lambda seed, task, v: make(seed), seconds))


def on_engine(models: Path, tasks, variant: P.Variant, trials: int) -> dict:
    return with_engine(models, lambda make: P.evaluate(make, tasks, variant, trials))


def with_engine(models: Path, use) -> dict:
    """Start the engine and call ``use(make_client)`` in a thread: the episodes' threads wait for
    this event loop."""
    from inference_gpu import ThreadClient
    from transformers import AutoTokenizer

    from lab.infer import gpu as I
    from lab.infer.production import Engine

    async def go() -> dict:
        engine = Engine(I.config("eval-bf16", models))
        try:
            await engine.warm_up()
            loop = asyncio.get_running_loop()
            tok = AutoTokenizer.from_pretrained(engine.config.model)
            body = await asyncio.to_thread(use, lambda seed: ThreadClient(engine, loop, tok, seed))
            return {"engine": engine.describe(), "temperature": I.EVAL_TEMPERATURE,
                    "top_k": I.EVAL_TOP_K, **body}  # fmt: skip
        finally:
            engine.close()

    return asyncio.run(go())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=sorted(G.PLANS))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--remote", default="")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--parts", default="", help="comma-separated parts to run (default: all)")
    ap.add_argument("--standin", action="store_true")
    ap.add_argument("--worker", default="", help="the one part this process computes")
    args = ap.parse_args()
    out = Out(Path(args.out), args.remote, kind=KIND)
    if args.worker:
        faulthandler.dump_traceback_later(G.part_seconds(args.worker) - 60)
        body = out.part(args.worker, work, args.worker, args)
        sys.stdout.flush()
        os._exit(1 if "error" in body else 0)  # not held up by an engine that will not stop
    from inference_gpu import stop_group

    t0 = time.time()
    names = args.parts.split(",") if args.parts else G.parts(args.plan)
    if "checkpoint" not in names and not (Path(args.data) / "models" / "bf16").exists():
        names = ["checkpoint", *names]
    for name in names:
        left = args.max_seconds - (time.time() - t0) if args.max_seconds else 10**6
        if left < 120:
            print(f"== {name}: skipped, time limit", flush=True)
            continue
        command = [sys.executable, __file__, args.plan, "--worker", name, "--out", args.out,
                   "--data", args.data, "--remote", args.remote, "--max-seconds", str(max(0, left - 300))] + ["--standin"] * args.standin  # fmt: skip
        process = subprocess.Popen(command, start_new_session=True)
        try:
            code = process.wait(timeout=min(left, G.part_seconds(name)))
        except subprocess.TimeoutExpired:
            code = "time limit"
        stop_group(process.pid)
        if not (Path(args.out) / f"{name}.json").exists():
            out.part(name, lambda code=code: _failed(code))
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    print(json.dumps({"parts": sorted(p.stem for p in Path(args.out).glob("*.json"))}))


def _failed(code) -> dict:
    raise RuntimeError(f"the part's process ended without a result ({code})")


if __name__ == "__main__":
    main()
