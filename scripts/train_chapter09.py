"""Train chapter 09's recorded CPU runs again (``lab.pretrain.runs``), one run per CPU core.

Needs the FineWeb-Edu shard in the cache (``scripts/sample_chapter09.py``). Every run writes
``data/fixtures/09/<name>.json`` (config, log, final evaluation, machine) and, where the plan
says so, its weights in float16 (``<name>.npz``). Runs that already exist are skipped unless
``--force``; ``--only`` takes name prefixes.

    uv run python scripts/train_chapter09.py --workers 4
    uv run python scripts/train_chapter09.py --only opt-muon --force

The 55 runs need about 1.8e15 FLOPs, 17 hours of one CPU core; the IsoFLOP runs at 1e14 are
the longest. ``--size tiny`` trains every run for a few steps (a smoke test, written nowhere).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import platform
import time

import numpy as np
import torch

from lab.pretrain import train as T
from lab.pretrain.data import RUNS_DIR, load_data
from lab.pretrain.runs import Planned, plan
from lab.pretrain.scaling import run_flops, size


def weights_fp16(model) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().numpy().astype(np.float16) for k, v in model.state_dict().items()}


def load_weights(name: str) -> dict[str, torch.Tensor]:
    with np.load(RUNS_DIR / f"{name}.npz") as f:
        return {k: torch.from_numpy(f[k].astype(np.float32)) for k in f.files}


def train_one(p: Planned, size_name: str, resume: dict | None = None, write: bool = True) -> dict:
    data = load_data(size_name)
    init = None
    if p.start and p.snapshot is None and write:  # continue from a recorded run's weights
        while not (RUNS_DIR / f"{p.start}.npz").exists():
            time.sleep(30)
        init = load_weights(p.start)
        src = T.load(p.start)
        tokens = src.final.get("web_pos")
        if tokens:  # read on where the base run stopped
            data.web.pos = tokens
    model, log, summary = T.pretrain(
        p.run, data, snapshots=p.snapshots, resume=resume, init=init, guard=T.Guard()
    )
    final = T.final_eval(model, data, p.run) if summary["status"] != "diverged" else {}
    final["web_pos"] = data.web.pos
    meta = {
        "status": summary["status"],
        "seconds": summary["seconds"],
        "tokens": summary["tokens"],
        "web_epochs": summary["web_epochs"],
        "size": size(p.run.model),
        "flops": run_flops(p.run.model, summary["tokens"], p.run.seq),
        "start": p.start,
        "snapshot": p.snapshot,
        "machine": f"{platform.machine()}, {platform.system()}, 1 thread",
        "torch": torch.__version__,
        "recorded": time.strftime("%Y-%m-%d"),
    }
    if write:
        rec = T.Record(p.name, p.run.to_dict(), log, final, meta)
        T.save(rec)
        if p.weights:
            np.savez_compressed(RUNS_DIR / f"{p.name}.npz", **weights_fp16(model))
    print(f"{p.name}: {meta['status']} in {meta['seconds']:.0f} s, val {final.get('val_bpb')}")
    return summary["snapshots"]


def job(args: tuple[list[Planned], str, bool]) -> None:
    group, size_name, write = args
    torch.set_num_threads(1)
    snapshots = train_one(group[0], size_name, write=write)  # tiny: ctx-* start fresh
    for p in group[1:]:  # branches from the snapshots of the first run
        train_one(p, size_name, resume=snapshots[p.snapshot], write=write)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", default="full", choices=["full", "tiny"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    planned = plan(args.size)
    write = args.size == "full"

    def wanted(p: Planned) -> bool:
        if args.only and not any(p.name.startswith(o) for o in args.only):
            return False
        return args.force or not write or not T.exists(p.name)

    groups: dict[str, list[Planned]] = {}
    for p in planned.values():
        key = p.start if p.snapshot is not None else p.name
        groups.setdefault(key, []).append(p)
    jobs = [g for g in groups.values() if any(wanted(p) for p in g)]

    def cost(g: list[Planned]) -> float:
        late = 1 if g[0].start else 0  # runs that wait for another run go last
        return (-late, sum(run_flops(p.run.model, p.run.tokens, p.run.seq) for p in g))

    jobs.sort(key=cost, reverse=True)
    print(f"{len(jobs)} jobs:", ", ".join(g[0].name for g in jobs))
    if args.workers == 1:
        for g in jobs:
            job((g, args.size, write))
        return
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for _ in pool.imap_unordered(job, [(g, args.size, write) for g in jobs]):
            pass


if __name__ == "__main__":
    main()
