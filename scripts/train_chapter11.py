"""Train and record the CPU runs of chapter 11 (``data/fixtures/11``).

    uv run python scripts/train_chapter11.py [--only NAME ...] [--force]

Runs that are already recorded are skipped unless ``--force``.
"""

from __future__ import annotations

import argparse
import platform
import time

import torch

from lab.align import preference as R
from lab.align import runs
from lab.posttrain import train as T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(runs.plan()))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    for name in args.only:
        if T.exists(name, R.RUNS_DIR) and not args.force:
            print(f"{name}: recorded, skipped")
            continue
        print(f"== {name}", flush=True)
        out = runs.run(name)
        rec, model = out if isinstance(out, tuple) else (out, None)
        rec.meta = {
            "machine": f"{platform.machine()}, {platform.system()}, {args.threads} threads",
            "threads": args.threads, "torch": torch.__version__,
            "recorded": time.strftime("%Y-%m-%d"),
        }  # fmt: skip
        T.save(rec, model, directory=R.RUNS_DIR)


if __name__ == "__main__":
    main()
