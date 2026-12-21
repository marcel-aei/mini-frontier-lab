"""Record chapter 09's measurements of trained models: recall, copying and the loss by position at
long contexts (lessons 09.11 and 09.12) and the CORE scores of four CPU models on the same items (lesson 09.13).

Needs the recorded weights of ``base-s0`` and the three ``ctx-*`` runs
(``scripts/train_chapter09.py``), the stored held-out tokens for the filler text
(``data/fixtures/09/val-head.npy``) and, for CORE, the eval bundle (downloaded once, 26 MB).

    uv run python scripts/record_chapter09.py            # both
    uv run python scripts/record_chapter09.py --only context
"""

from __future__ import annotations

import argparse
import json
import os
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
SAMPLING = {"temperature": 0.8, "top_p": 0.95, "seed": 0}  # the demo's sampled continuations
CORE_LIMIT = 500
CORE_MODELS = (
    "base-s0",
    "moe-s0",
    "attn-mla-s0",
    "opt-muon-0.02",
)  # items per task, as nanochat evaluates during training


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
    """CORE of the recorded models with weights, on the same items: one file, resumable."""
    path = RUNS_DIR / "core-cpu.json"
    out = (
        json.loads(path.read_text())
        if path.exists()
        else {"synthetic": False, "limit": CORE_LIMIT, "models": {}}
    )
    tok = lab_tokenizer()
    for name in CORE_MODELS:
        if name in out["models"]:
            continue
        model = T.load(name).model()
        start = time.perf_counter()
        with torch.no_grad():
            result = core.evaluate(model, tok.encode, model.cfg.max_seq, limit=CORE_LIMIT)
        result["seconds"] = round(time.perf_counter() - start, 1)
        out["models"][name] = result
        path.write_text(json.dumps(out) + "\n")
        print(f"{name}: CORE {result['core']:.4f} in {result['seconds']:.0f} s", flush=True)


def core_texts() -> list:
    """Every CORE item as one text: the question with its correct answer."""
    from lab.data.contamination import TestItem

    out = []
    for task in core.TASKS:
        for i, it in enumerate(core.items(task)):
            if task.kind == core.MC:
                text = f"{it['query']} {it['choices'][it['gold']]}"
            elif task.kind == core.SCHEMA:
                text = f"{it['context_options'][it['gold']]} {it['continuation']}"
            else:
                text = f"{it['context']} {it['continuation']}"
            out.append(TestItem(f"{task.label}:{i}", task.label, text))
    return out


def record_contamination() -> None:
    """13-grams of every CORE item against the training documents of the shard (needs pyarrow)."""
    import pyarrow.parquet as pq

    from lab.data.contamination import Index
    from lab.pretrain.data import SHARD, VAL_DOCS, cache_dir

    items = core_texts()
    index = Index(items, n=13, short=False)
    docs = pq.read_table(cache_dir() / "09" / SHARD).column("text").to_pylist()[:-VAL_DOCS]
    start = time.perf_counter()
    cover = index.coverage(docs)
    out = {"synthetic": False, "n": 13, "documents": len(docs), "tasks": {}}
    for it, c, g in zip(items, cover, index.grams, strict=True):
        t = out["tasks"].setdefault(it.suite, {"items": 0, "with_grams": 0, "any": 0, "half": 0})
        t["items"] += 1
        t["with_grams"] += bool(g)
        t["any"] += c > 0
        t["half"] += c >= 0.5
    out["seconds"] = round(time.perf_counter() - start, 1)
    (RUNS_DIR / "contamination.json").write_text(json.dumps(out, indent=1) + "\n")
    for label, t in out["tasks"].items():
        print(
            f"{label}: {t['any']} of {t['items']} items share a 13-gram, {t['half']} half of theirs"
        )


def _shard_hits(i: int) -> tuple[int, int, list[int]]:
    """Download one training shard of the GPU runs, keep only the test grams it contains."""
    import subprocess
    import tempfile
    from pathlib import Path

    import pyarrow.parquet as pq

    from lab.pretrain import gpu
    from lab.pretrain.data import REVISION

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "shard.parquet"
        url = gpu.FINEWEB_SHARDS.format(rev=REVISION, i=i)
        subprocess.run(["curl", "-sSfL", "--retry", "4", "-o", str(path), url], check=True)
        docs = pq.read_table(path).column("text").to_pylist()
    seen: set[int] = set()
    for text in docs:
        seen |= {h for h in _INDEX._grams(text) if h in _INDEX.owner}
    return i, len(docs), sorted(seen)


_INDEX = None


def _init_index() -> None:
    from lab.data.contamination import Index

    global _INDEX
    _INDEX = Index(core_texts(), n=13, short=False)


def record_contamination_gpu(workers: int = 4) -> None:
    """The same check on every training shard of the GPU runs (files 1 to 120; file 0 is
    their validation set). Resumable: each finished shard is kept in a scratch file."""
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    from lab.pretrain import gpu

    items = core_texts()
    _init_index()
    scratch = Path(os.environ.get("CONTAMINATION_SCRATCH", "/tmp/contamination-gpu.jsonl"))
    done = {}
    if scratch.exists():
        for line in scratch.read_text().splitlines():
            r = json.loads(line)
            done[r["shard"]] = r
    todo = [i for i in range(1, gpu.PLANS["prep"].shards) if i not in done]
    start = time.perf_counter()
    with ProcessPoolExecutor(workers, initializer=_init_index) as pool:
        for i, n_docs, seen in pool.map(_shard_hits, todo):
            done[i] = {"shard": i, "documents": n_docs, "seen": seen}
            with scratch.open("a") as f:
                f.write(json.dumps(done[i]) + "\n")
            print(f"shard {i}: {n_docs} documents, {len(seen)} test grams", flush=True)
    seen = set().union(*(set(r["seen"]) for r in done.values()))
    cover = [len(g & seen) / max(1, len(g)) for g in _INDEX.grams]
    out = {
        "synthetic": False,
        "n": 13,
        "shards": sorted(done),
        "documents": sum(r["documents"] for r in done.values()),
        "tasks": {},
    }
    out["touched"] = {}  # per task: [item index in nanochat's order, share of its grams found]
    for it, c, g in zip(items, cover, _INDEX.grams, strict=True):
        t = out["tasks"].setdefault(it.suite, {"items": 0, "with_grams": 0, "any": 0, "half": 0})
        if c > 0:
            out["touched"].setdefault(it.suite, []).append([t["items"], round(c, 3)])
        t["items"] += 1
        t["with_grams"] += bool(g)
        t["any"] += c > 0
        t["half"] += c >= 0.5
    out["seconds"] = round(time.perf_counter() - start, 1)
    (RUNS_DIR / "gpu" / "contamination.json").write_text(json.dumps(out) + "\n")
    for label, t in out["tasks"].items():
        print(f"{label}: {t['any']} of {t['items']} share a 13-gram, {t['half']} half of theirs")


def record_generations(folder: str | None = None) -> None:
    """Greedy continuations of the published main-run model (downloads 1.9 GB once, or reads a
    local folder with the same files)."""
    from lab.pretrain import examples as ex
    from lab.pretrain import gpu

    model, enc = gpu.load_published(folder) if folder else gpu.load_published()
    torch.manual_seed(0)
    out = {"synthetic": False, "model": gpu.PUBLISHED, "new_tokens": 48}
    out["prompts"] = ex.demo_prompts()
    out["greedy"] = ex.continue_prompts(model, enc)
    out["sampled"] = ex.continue_prompts(model, enc, **SAMPLING)
    out["sampling"] = SAMPLING
    (RUNS_DIR / "gpu" / "generations.json").write_text(json.dumps(out, indent=1) + "\n")
    for name in out["prompts"]:
        print(f"--- {name}\n{out['greedy'][name]}\n~~~\n{out['sampled'][name]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=["recall", "context", "core", "contamination", "contamination-gpu", "generations"],
    )
    args = parser.parse_args()
    if args.only in (None, "recall"):
        record_recall()
    if args.only in (None, "context"):
        record_context()
    if args.only == "contamination":  # needs the shard and pyarrow: run on its own
        record_contamination()
    if args.only == "generations":
        record_generations(os.environ.get("MODEL_FOLDER"))
    if args.only == "contamination-gpu":  # downloads 120 shards (11 GB), one at a time
        record_contamination_gpu()
    if args.only in (None, "core"):
        record_core()


if __name__ == "__main__":
    main()
