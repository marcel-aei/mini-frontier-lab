"""Train and record the CPU runs of chapter 11 (``data/fixtures/11``).

    uv run python scripts/train_chapter11.py [--only NAME ...] [--force]

Runs that are already recorded are skipped unless ``--force``.
"""

from __future__ import annotations

import argparse

import torch

from lab.align import preference as R
from lab.align import sae as S
from lab.posttrain import train as T

INIT = "sft-anthropic"  # chapter 10's distilled card model: the policy whose failures are ranked
RUNS = {
    "rm": lambda: R.reward_model(R.RMRun("rm", INIT)),
    "dpo": lambda: R.dpo(R.DPORun("dpo", INIT)),
    "dpo-lr5e-6": lambda: R.dpo(R.DPORun("dpo-lr5e-6", INIT, lr=5e-6)),
    "dpo-beta0.5": lambda: R.dpo(R.DPORun("dpo-beta0.5", INIT, beta=0.5)),
    "dpo-nll": lambda: R.dpo(R.DPORun("dpo-nll", INIT, nll=1.0)),
    "sae": lambda: S.record(),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(RUNS))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    for name in args.only:
        if T.exists(name, R.RUNS_DIR) and not args.force:
            print(f"{name}: recorded, skipped")
            continue
        print(f"== {name}", flush=True)
        out = RUNS[name]()
        rec, model = out if isinstance(out, tuple) else (out, None)
        T.save(rec, model, directory=R.RUNS_DIR)


if __name__ == "__main__":
    main()
