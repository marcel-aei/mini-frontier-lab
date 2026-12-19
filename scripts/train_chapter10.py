"""Train chapter 10's recorded CPU runs again (``lab.posttrain.runs``), one run per CPU core.

Every run writes ``data/fixtures/10/<name>.json`` (config, log, the action on every eval card,
machine) and, where the plan says so, its weights (``<name>.npz``). A GRPO run waits for the
weights of the run it starts from. Runs that already exist are skipped unless ``--force``;
``--only`` takes name prefixes.

    uv run python scripts/train_chapter10.py --workers 4
    uv run python scripts/train_chapter10.py --only grpo --force

With ``--snapshots DIR`` a GRPO run saves its state there at every evaluation and continues from
it when started again, and every finished record is copied to ``DIR/records``: for machines that
restart before a run ends.
"""

from __future__ import annotations

import argparse
import functools
import multiprocessing as mp
import platform
import shutil
import time
from pathlib import Path

import torch

from lab.posttrain import train as T
from lab.posttrain.runs import plan


def train_one(name: str, snapshots: Path | None = None) -> None:
    torch.set_num_threads(1)
    run = plan()[name]
    if isinstance(run, T.GRPORun):
        while not (T.RUNS_DIR / f"{run.init}.npz").exists():
            time.sleep(30)
        rec, model = T.grpo(
            run, log_fn=lambda row: print(name, row, flush=True), snapshots=snapshots
        )
    else:
        rec, model = T.sft(run, log_fn=lambda row: print(name, row, flush=True))
    rec.meta = {
        "machine": f"{platform.machine()}, {platform.system()}, 1 thread",
        "torch": torch.__version__,
        "recorded": time.strftime("%Y-%m-%d"),
    }
    T.save(rec, model if run.save_weights else None)
    if snapshots is not None:
        (snapshots / "records").mkdir(parents=True, exist_ok=True)
        for f in T.RUNS_DIR.glob(f"{name}.*"):
            shutil.copy(f, snapshots / "records" / f.name)
        (snapshots / f"{name}.pt").unlink(missing_ok=True)
    print(f"{name}: {rec.k}/{rec.n} in {rec.final['seconds']:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--snapshots", type=Path, default=None)
    args = ap.parse_args()
    from lab.posttrain import teachers

    teachers.require_recorded()
    names = [
        n for n in plan()
        if (not args.only or any(n.startswith(p) for p in args.only))
        and (args.force or not T.exists(n))
    ]  # fmt: skip
    # SFT first: the GRPO runs wait for the distilled model
    order = ("sft-anthropic", "sft", "lora", "grpo", "ppo", "hack", "report")
    names.sort(key=lambda n: ([n.startswith(p) for p in order].index(True), n != "grpo"))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.map(functools.partial(train_one, snapshots=args.snapshots), names, chunksize=1)


if __name__ == "__main__":
    main()
