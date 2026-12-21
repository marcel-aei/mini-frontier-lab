"""Check the lab's CORE port against nanochat's reference numbers for GPT-2 (124M).

The eval bundle ships the scores nanochat measured for GPT-2 per task
(``openai-community-gpt2.csv``). This script evaluates the same model with ``lab.pretrain.core``
on a subsample of each task and writes, per task, the lab's accuracy with its n and the
reference, to ``data/fixtures/09/core-gpt2.json``. A port that renders the prompts, picks the
few-shot examples or scores the choices differently shows up here as tasks outside their
intervals. As in nanochat's evaluation of Hugging Face models, every prompt starts with GPT-2's
``<|endoftext|>`` token.

Runs on a CPU; downloads GPT-2 from Hugging Face (500 MB) and needs ``transformers``:

    uv run --with transformers python scripts/check_core_gpt2.py --limit 500
"""

from __future__ import annotations

import argparse
import csv
import json
import time

import torch

from lab.pretrain import core
from lab.pretrain.data import RUNS_DIR

MODEL = "openai-community/gpt2"
REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"


def reference() -> dict[str, float]:
    """nanochat's accuracy of GPT-2 per task, from the eval bundle."""
    out = {}
    with open(core.bundle_dir() / "openai-community-gpt2.csv") as f:
        for row in csv.reader(f):
            label, acc = row[0].strip(), row[1].strip()
            if label not in ("Task", "CORE") and acc:
                out[label] = float(acc)
    return out


def main() -> None:
    from transformers import AutoTokenizer, GPT2LMHeadModel

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=500)
    args = parser.parse_args()
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = GPT2LMHeadModel.from_pretrained(MODEL, revision=REVISION).eval()
    bos = tok.bos_token_id

    def encode(text: str) -> list[int]:
        return [bos, *tok.encode(text)]

    path = RUNS_DIR / "core-gpt2.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    if done.get("limit") != args.limit:
        done = {"accuracy": {}, "centered": {}, "n": {}, "seconds": 0.0}
    for task in core.TASKS:  # one task at a time, saved after each: the run can be resumed
        if task.label in done["accuracy"]:
            continue
        start = time.perf_counter()
        with torch.no_grad():
            r = core.evaluate(model, encode, max_seq=1024, limit=args.limit, tasks=[task])
        for key in ("accuracy", "centered", "n"):
            done[key][task.label] = r[key][task.label]
        done["seconds"] = round(done["seconds"] + time.perf_counter() - start, 1)
        done["limit"] = args.limit
        path.write_text(json.dumps(done, indent=1) + "\n")
        print(f"{task.label}: {r['accuracy'][task.label]:.3f}", flush=True)
    result = done
    result["core"] = sum(result["centered"].values()) / len(result["centered"])
    result.update(
        model=MODEL,
        revision=REVISION,
        limit=args.limit,
        reference=reference(),
        reference_core=core.GPT2_SMALL_CORE,
        synthetic=False,
    )
    (RUNS_DIR / "core-gpt2.json").write_text(json.dumps(result, indent=1) + "\n")
    print(
        f"CORE {result['core']:.4f} on {args.limit} items per task; reference {core.GPT2_SMALL_CORE}"
    )


if __name__ == "__main__":
    main()
