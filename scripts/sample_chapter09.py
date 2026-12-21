"""Download chapter 09's FineWeb-Edu shard, check it, and tokenize it with the lab's tokenizer.

The shard is ``shard_00000.parquet`` of ``karpathy/fineweb-edu-100b-shuffle`` (the shuffled
FineWeb-Edu that nanochat trained on), at a fixed revision, checked by its SHA-256. Its documents
are tokenized with chapter 08's 4,096-token tokenizer, joined by a blank line; the last 2,000
documents are the validation set. The tokens go to the cache (``LAB_CACHE_DIR``, default
``~/.cache/mini-frontier-lab``), the first tokens of the training stream to
``data/fixtures/09/train-head.npy`` for the replay tests. Needs the network and ``pyarrow``:

    uv run --with pyarrow python scripts/sample_chapter09.py

License of the data: ODC-By 1.0, with the Common Crawl terms of use (see the dataset card).
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

import numpy as np

from lab.data.mix import lab_tokenizer
from lab.pretrain.data import (
    HEAD_TOKENS,
    REPO,
    REVISION,
    RUNS_DIR,
    SHA256,
    SHARD,
    VAL_DOCS,
    VAL_HEAD_TOKENS,
    tokens_path,
)


def download(dest: Path) -> Path:
    if not dest.exists():
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{SHARD}"
        print("downloading", url)
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    if digest != SHA256:
        raise SystemExit(f"SHA-256 of {dest} is {digest}, expected {SHA256}")
    return dest


def tokenize(texts: list[str]) -> np.ndarray:
    tok = lab_tokenizer()
    sep = tok.encode("\n\n")
    out: list[int] = []
    for i, t in enumerate(texts):
        if i:
            out.extend(sep)
        out.extend(tok.encode(t))
    return np.array(out, dtype=np.uint16)


def main() -> None:
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default=str(tokens_path().parent / SHARD))
    args = parser.parse_args()
    path = download(Path(args.parquet))
    texts = pq.read_table(path).column("text").to_pylist()
    print(f"{len(texts)} documents, {sum(map(len, texts)) / 1e6:.1f} M characters")
    train = tokenize(texts[:-VAL_DOCS])
    val = tokenize(texts[-VAL_DOCS:])
    out = tokens_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, train=train, val=val)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(RUNS_DIR / "train-head.npy", train[:HEAD_TOKENS])
    np.save(RUNS_DIR / "val-head.npy", val[:VAL_HEAD_TOKENS])
    print(f"train {len(train):,} tokens, val {len(val):,} tokens -> {out}")


if __name__ == "__main__":
    main()
