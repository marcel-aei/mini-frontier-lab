"""Train chapter 10's recorded CPU runs again (``lab.posttrain.runs``), one run per CPU core.

Every run writes ``data/fixtures/10/<name>.json`` (config, log, the action on every eval card,
machine) and, where the plan says so, its weights (``<name>.npz``). A GRPO run waits for the
weights of the run it starts from. Runs that already exist are skipped unless ``--force``;
``--only`` takes name prefixes.

    uv run python scripts/train_chapter10.py --workers 4
    uv run python scripts/train_chapter10.py --only grpo --force
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import platform
import time

import torch

from lab.posttrain import train as T
from lab.posttrain.runs import plan


def train_one(name: str) -> None:
    torch.set_num_threads(1)
    run = plan()[name]
    if isinstance(run, T.GRPORun | T.DPORun):
        while not (T.RUNS_DIR / f"{run.init}.npz").exists():
            time.sleep(30)
        fn = T.grpo if isinstance(run, T.GRPORun) else T.dpo
        rec, model = fn(run, log_fn=lambda row: print(name, row, flush=True))
    else:
        rec, model = T.sft(run, log_fn=lambda row: print(name, row, flush=True))
    rec.meta = {
        "machine": f"{platform.machine()}, {platform.system()}, 1 thread",
        "torch": torch.__version__,
        "recorded": time.strftime("%Y-%m-%d"),
    }
    T.save(rec, model if run.save_weights else None)
    print(f"{name}: {rec.k}/{rec.n} in {rec.final['seconds']:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    names = [
        n for n in plan()
        if (not args.only or any(n.startswith(p) for p in args.only))
        and (args.force or not T.exists(n))
    ]  # fmt: skip
    # SFT first: the GRPO runs wait for the distilled model
    order = ("sft-anthropic", "sft", "lora", "grpo", "hack", "dpo")
    names.sort(key=lambda n: ([n.startswith(p) for p in order].index(True), n != "grpo"))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.map(train_one, names, chunksize=1)


if __name__ == "__main__":
    main()
