"""Trains the recorded runs of chapter 07 and writes them to ``data/fixtures/07``.

    uv run python scripts/train_chapter07.py                 # every run, full size
    uv run python scripts/train_chapter07.py --only grokking # one run

Runs on a CPU with one thread per run: the documents model took about an hour, each
modular-addition run about two hours; the set ran in about three and a half hours on four cores,
four runs at a time. The runs are deterministic for a given machine and thread count;
``tests/test_model.py`` checks the first steps with one thread.

| Run | What it is | Weights kept |
|---|---|---|
| docs-gpt | byte-level GPT on the documents of 40 other companies, measured on the customer's | yes |
| grokking | modular addition, p = 113, weight decay 1, seed 0 | yes |
| grokking-seed1, grokking-seed2 | the same with two other initializations | no |
| grokking-no-decay | the same without weight decay, the control | no |
| grokking-small-init | seed 0 with the initialization of GPT-2, no biases, float32 loss | no |
"""

from __future__ import annotations

import argparse
import functools
import os
import platform
import time
from dataclasses import replace

import torch

from lab.model.grokking import GROK_RUNS, train_grok
from lab.model.train import LM_RUNS, lm_config, save_run, train_lm


def meta(seconds: float) -> dict:
    return {
        "torch": torch.__version__.split("+")[0],
        "threads": torch.get_num_threads(),
        "machine": platform.machine(),
        "seconds": round(seconds),
    }


def progress(name: str, row: dict) -> None:
    """Print every thousandth log row, so that a long run shows where it is."""
    if row["step"] % 1000 == 0:
        print(name, {k: v for k, v in row.items() if k != "embed_freq_norms"}, flush=True)


def grok_runs(size: str) -> dict:
    base = GROK_RUNS[size]
    return {
        "grokking": (base, True),
        "grokking-seed1": (replace(base, seed=1), False),
        "grokking-seed2": (replace(base, seed=2), False),
        "grokking-no-decay": (replace(base, weight_decay=0.0), False),
        # the first recording: GPT-2 initialization, no biases, loss in float32
        "grokking-small-init": (
            replace(base, init="small", bias=False, loss_dtype="float32"),
            False,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", default="full", choices=["tiny", "small", "full"])
    parser.add_argument("--only", default=None, help="name of one run")
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    os.environ.setdefault("LAB_SIZE", args.size)

    names = ["docs-gpt", *grok_runs(args.size)]
    for name in names if args.only is None else [args.only]:
        start = time.perf_counter()
        if name == "docs-gpt":
            run = LM_RUNS[args.size]
            model, log = train_lm(run)
            path = save_run(name, model, lm_config(run), log, meta(time.perf_counter() - start))
        else:
            run, keep = grok_runs(args.size)[name]
            model, log = train_grok(run, report=functools.partial(progress, name))
            path = save_run(
                name, model if keep else None, run.to_dict(), log, meta(time.perf_counter() - start)
            )
        print(f"{name}: {log[-1]} -> {path}")


if __name__ == "__main__":
    main()
