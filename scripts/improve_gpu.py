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
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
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
    if part == "learn":
        return learn(models, args)
    suite = part in G.SUITE
    variant = G.VARIANTS[part]
    if suite:
        from lab.evals import examples as E

        tasks, trials = E.tasks(), G.SUITE_TRIALS
    else:
        tasks, trials = [T.check_visible(t) for t in T.dev()], G.TRIALS
    if args.standin:
        from lab.improve.standin import Oracle

        return P.evaluate(lambda seed: Oracle(tasks[(seed - 1) % len(tasks)]), tasks, variant, 1)
    weights = "learned" if part in G.LEARNED else "bf16"
    if not (models / weights).exists():
        raise FileNotFoundError(f"no model {weights}: the training has not finished")
    return on_engine(models, tasks, variant, trials, model=str(models / weights))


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


def learn(models: Path, args) -> dict:
    """GRPO (``lab.improve.learn``): the learner in a process of its own next to the engine."""
    from lab.improve import learn as L

    folder = Path(tempfile.mkdtemp(prefix="learn-", dir="/dev/shm"))
    deadline = time.time() + (args.max_seconds or 10**6) - len(G.LEARNED) * G.AFTER
    log = Path(args.out) / "learn-log.json"

    def save(body: dict) -> None:  # a run that is cut keeps its curve
        log.write_text(json.dumps({"synthetic": False, "kind": f"{KIND}: learn-log", **body}))
        if args.remote:
            from lab.core.store import upload

            upload(log, f"{args.remote}/{log.name}")

    if args.standin:
        from lab.improve.standin import Pretend, learner_thread

        engine = Pretend()
        learner = learner_thread(folder, engine)
        body = L.learn(engine.client, engine.load, engine.probe, learner, folder, rounds=args.rounds or 3,
                       drawn=32, save=save)  # fmt: skip
        learner.end()
        shutil.rmtree(folder)
        return body
    command = [sys.executable, str(Path(__file__).resolve()), "si-learn", "--learner", str(folder),
               "--data", args.data]  # fmt: skip
    process = subprocess.Popen(command)

    def use(make, engine, call) -> dict:
        learner = L.LearnerProcess(folder, lambda: process.poll() is None)
        print(f"learn: {learner.ready['matrices']} matrices", flush=True)

        def probe() -> list:
            clients = [make(1, temperature=0.0, top_k=0) for _ in range(4)]
            tasks = L.tickets(0, 4)
            return [P.play(c, t, P.RECORD, 256).reply for c, t in zip(clients, tasks, strict=True)]

        def client(seed: int, task, turns: list):
            return make(seed, temperature=1.0, top_k=0, record=turns)

        body = L.learn(client, lambda path: call(engine.load(str(path))), probe, learner, folder,
                       rounds=args.rounds or L.ROUNDS, deadline=deadline, save=save)  # fmt: skip
        learner.end()
        return body

    try:
        body = with_engine(models, use, control=True, memory=0.5, max_len=32_768)
        shutil.copytree(body.pop("weights"), models / "learned")
    finally:
        process.terminate()
        shutil.rmtree(folder, ignore_errors=True)
    if args.remote:
        from lab.core.store import upload

        upload(models / "learned", f"{args.remote}/model")
    return body


def learner_program(folder: Path, models: Path) -> None:
    from posttrain_gpu import load, logprobs

    from lab.improve import learn as L

    L.learner_loop(folder, lambda: L.Learner(models / "bf16", load, logprobs, "cuda"))


def on_engine(models: Path, tasks, variant: P.Variant, trials: int, **change) -> dict:
    return with_engine(models, lambda make: P.evaluate(make, tasks, variant, trials), **change)


def with_engine(models: Path, use, control: bool = False, **change) -> dict:
    """Start the engine and call ``use(make_client)`` in a thread: the episodes' threads wait for
    this event loop. ``change`` replaces fields of the engine's configuration; with ``control``,
    ``use`` also gets the engine and ``call``, which runs one of its coroutines."""
    from inference_gpu import ThreadClient
    from transformers import AutoTokenizer

    from lab.infer import gpu as I
    from lab.infer.production import Engine

    async def go() -> dict:
        engine = Engine(replace(I.config("eval-bf16", models), **change))
        try:
            await engine.warm_up()
            loop = asyncio.get_running_loop()
            tok = AutoTokenizer.from_pretrained(engine.config.model)

            def make(seed: int, **kw) -> ThreadClient:
                return ThreadClient(engine, loop, tok, seed, **kw)

            def call(coroutine):
                return asyncio.run_coroutine_threadsafe(coroutine, loop).result()

            body = await asyncio.to_thread(use, make, *((engine, call) if control else ()))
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
    ap.add_argument("--learner", default="", help="this process is the learner; its folder")
    ap.add_argument("--rounds", type=int, default=0, help="rounds of training (0: the default)")
    args = ap.parse_args()
    if args.learner:
        return learner_program(Path(args.learner), Path(args.data) / "models")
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
                   "--data", args.data, "--remote", args.remote, "--max-seconds", str(max(0, left - 300)), "--rounds", str(args.rounds)] + ["--standin"] * args.standin  # fmt: skip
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
