"""Record chapter 09's measurements of trained models: recall, copying and the loss by position at
long contexts (lesson 09.6) and the CORE score of the base model on the CPU (lesson 09.7).

Needs the recorded weights of ``base-s0`` and the three ``ctx-*`` runs
(``scripts/train_chapter09.py``), the stored held-out tokens for the filler text
(``data/fixtures/09/val-head.npy``) and, for CORE, the eval bundle (downloaded once, 26 MB).

    uv run python scripts/record_chapter09.py            # both
    uv run python scripts/record_chapter09.py --only context
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import torch

from lab.data.mix import lab_tokenizer
from lab.model.gpt import GPT
from lab.pretrain import context, core
from lab.pretrain import train as T
from lab.pretrain.data import RUNS_DIR, val_head_tokens

RECALL_MODELS = ("base-s0", "ctx-plain", "ctx-interp", "ctx-base")
RECALL_N = 64
REPEAT_LENGTHS = (256, 1024)
REPEAT_N = 32
POSITION_LENGTHS = (1024, 2048)
POSITION_TOKENS = 1 << 16  # all of the stored held-out tokens
CORE_LIMIT = 500  # items per task, as nanochat evaluates during training


def long_model(name: str, length: int = max(context.LENGTHS)) -> GPT:
    """The recorded model with room for ``length`` positions (the rotary tables are extended,
    the weights stay as trained)."""
    rec = T.load(name)
    model = rec.model()
    if model.cfg.max_seq < length:
        longer = GPT(replace(model.cfg, max_seq=length))
        longer.load_state_dict(model.state_dict())  # the rotary tables are not in it
        model = longer.eval()
    return model


def record_recall() -> None:
    filler = val_head_tokens().tolist()  # held-out documents, stored with the runs
    out = {"synthetic": False, "n": RECALL_N, "lengths": list(context.LENGTHS), "models": {}}
    for name in RECALL_MODELS:
        model = long_model(name)
        rows = []
        for length in context.LENGTHS:
            r = context.recall(model, filler, length, n=RECALL_N)
            rows.append(r.__dict__)
            print(f"{name} at {length}: {r.hits}/{r.n}, {r.bits:.1f} bits vs {r.bits_without:.1f}")
        out["models"][name] = rows
    (RUNS_DIR / "recall.json").write_text(json.dumps(out, indent=1) + "\n")


def record_context() -> None:
    """Copying a repeated passage, and the loss by position in long windows of held-out text."""
    filler = val_head_tokens().tolist()
    out = {"synthetic": False, "models": {}}
    for name in RECALL_MODELS:
        entry = {"repeat": {}, "positions": {}}
        for length in REPEAT_LENGTHS:
            bits = context.repeat(long_model(name, length), filler, length, n=REPEAT_N)
            entry["repeat"][str(length)] = bits.round(4).tolist()
            print(
                f"{name} repeat at {length}: {bits[:, 0].mean():.2f} vs {bits[:, 1].mean():.2f} bits"
            )
        for length in POSITION_LENGTHS:
            n = POSITION_TOKENS // length
            bits = context.position_bits(long_model(name, length), filler, length, n=n)
            entry["positions"][str(length)] = bits.round(4).tolist()
            print(f"{name} positions at {length}: {bits.mean(0).round(2).tolist()}", flush=True)
        out["models"][name] = entry
    (RUNS_DIR / "context.json").write_text(json.dumps(out) + "\n")


def record_core() -> None:
    rec = T.load("base-s0")
    model = rec.model()
    tok = lab_tokenizer()
    start = time.perf_counter()
    torch.set_num_threads(4)
    with torch.no_grad():
        result = core.evaluate(
            model,
            tok.encode,
            model.cfg.max_seq,
            limit=CORE_LIMIT,
            report=lambda label, acc: print(f"{label}: {acc:.3f}", flush=True),
        )
    result.update(
        model="base-s0",
        limit=CORE_LIMIT,
        seconds=round(time.perf_counter() - start, 1),
        synthetic=False,
    )
    (RUNS_DIR / "core-base.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"CORE {result['core']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=["recall", "context", "core"])
    args = parser.parse_args()
    if args.only in (None, "recall"):
        record_recall()
    if args.only in (None, "context"):
        record_context()
    if args.only in (None, "core"):
        record_core()


if __name__ == "__main__":
    main()
