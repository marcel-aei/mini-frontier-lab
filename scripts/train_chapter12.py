"""Train chapter 12's recorded CPU runs: chapter 09's base model with fp8 matrix multiplications.

Each run repeats a ``base-s*`` run of chapter 09 (same seed, same data, same steps) with every
linear layer of the blocks replaced by ``lab.hardware.fp8.Fp8Linear``: ``fp8-s*`` with one scale
per tensor, ``fp8-unscaled-s0`` without scales. The paired difference to the bf16-free base run
of the same seed is compared with the spread of the base run's three seeds (lesson 12.9).
Needs the FineWeb-Edu shard in the cache (``scripts/sample_chapter09.py``); writes
``data/fixtures/12/<name>.json``. About 25 minutes per run on one core.

    uv run python scripts/train_chapter12.py --workers 4
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import platform
import time
from dataclasses import asdict

import torch

from lab.hardware import examples as X
from lab.hardware import fp8
from lab.pretrain import train as T
from lab.pretrain.data import load_data
from lab.pretrain.runs import plan


def runs(size: str = "full") -> dict:
    """name -> (chapter 09's run it repeats, scaled)."""
    base = plan(size)
    out = {f"fp8-s{s}": (base[f"base-s{s}"].run, True) for s in (0, 1, 2)}
    out["fp8-unscaled-s0"] = (base["base-s0"].run, False)
    return out


def train_one(name: str, size: str) -> None:
    torch.set_num_threads(1)
    run, scaled = runs(size)[name]
    data = load_data(size)
    model, log, summary = T.pretrain(
        run, data, guard=T.Guard(), wrap=lambda m: fp8.to_fp8(m, scaled)
    )
    final = T.final_eval(model, data, run) if summary["status"] != "diverged" else {}
    body = {
        "synthetic": False,
        "kind": "training run",
        "data": "FineWeb-Edu shard (real), domain text and customer documents (synthetic)",
        "config": run.to_dict(),
        "fp8": {"scaled": scaled, "layers": "every linear layer of the blocks"},
        "log": log,
        "final": final,
        "meta": {
            "status": summary["status"],
            "seconds": summary["seconds"],
            "machine": f"{platform.machine()}, {platform.system()}, 1 thread",
            "torch": torch.__version__,
            "recorded": time.strftime("%Y-%m-%d"),
        },
    }
    if size == "full":
        X.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        (X.RUNS_DIR / f"{name}.json").write_text(json.dumps(body, indent=1) + "\n")
    print(
        f"{name}: {summary['status']} in {summary['seconds']:.0f} s, val {final.get('val_bpb')}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="full", choices=["full", "tiny"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    names = [n for n in runs(args.size) if not args.only or any(n.startswith(o) for o in args.only)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        pool.starmap(train_one, [(n, args.size) for n in names])


if __name__ == "__main__":
    main()
