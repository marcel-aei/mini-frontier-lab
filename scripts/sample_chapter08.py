"""Draw chapter 08's web sample from the FineWeb-Edu annotations and store it as a recording.

The sample is a seeded draw of documents from one shard of
``HuggingFaceFW/fineweb-edu-llama3-annotations``: web pages that passed FineWeb's filters and
deduplication, each with the educational score (0 to 5) that Llama-3-70B gave its first
1,500 characters. FineWeb-Edu keeps the pages with a score of 3 or more. The lessons and tests
read the stored sample; this script draws it again and needs the network and ``pyarrow``:

    uv run --with pyarrow python scripts/sample_chapter08.py

License of the data: ODC-By 1.0, with the Common Crawl terms of use (see the dataset card).
"""

from __future__ import annotations

import argparse
import ast
import gzip
import json
import urllib.request
from pathlib import Path

import numpy as np

REPO = "HuggingFaceFW/fineweb-edu-llama3-annotations"
REVISION = "72df4c92fb1b48beceb16016e8f695ec40a6c3a5"
SHARD = "data/train-00000-of-00008.parquet"
OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "08"
N_DOCS = 10_000
MAX_CHARS = 6_000
SEED = 0


def main() -> None:
    import pyarrow.parquet as pq

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", default="/tmp/fineweb-edu-annotations.parquet")
    args = parser.parse_args()
    cache = Path(args.cache)
    if not cache.exists():
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{SHARD}"
        urllib.request.urlretrieve(url, cache)
    table = pq.read_table(cache, columns=["text", "metadata", "score"])
    rows = np.random.default_rng(SEED).choice(table.num_rows, N_DOCS, replace=False)
    rows.sort()
    texts = table.column("text").take(rows).to_pylist()
    metas = table.column("metadata").take(rows).to_pylist()
    scores = table.column("score").take(rows).to_pylist()
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / "web-sample.jsonl.gz", "wt", encoding="utf-8", compresslevel=9) as f:
        for row, text, meta, score in zip(rows, texts, metas, scores):
            meta = meta if isinstance(meta, dict) else ast.literal_eval(meta)
            doc = {
                "id": f"ann0-{int(row):05d}",
                "url": meta["url"],
                "dump": meta["dump"],
                "score": int(score),
                "chars": len(text),
                "text": text[:MAX_CHARS],
            }
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    meta = {
        "synthetic": False,
        "source": f"https://huggingface.co/datasets/{REPO}",
        "revision": REVISION,
        "shard": SHARD,
        "rows_in_shard": table.num_rows,
        "n_docs": N_DOCS,
        "seed": SEED,
        "max_chars": MAX_CHARS,
        "note": "texts longer than max_chars are cut; 'chars' is the original length. The "
        "score was given to the first 1,500 characters of each page.",
        "license": "ODC-By 1.0; Common Crawl terms of use",
    }
    (OUT / "web-sample.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{N_DOCS} documents -> {OUT / 'web-sample.jsonl.gz'}")


if __name__ == "__main__":
    main()
