"""Records what a local named-entity model finds in the installer batches, for lesson 06.13.

The gateway's rules find formats and the names on a list. A named-entity recognition (NER) model
recognizes names from context instead. GLiNER (Zaratiana et al., 2023, arXiv 2311.08526) is a
small bidirectional encoder that takes the kinds to look for as plain-text labels; the PII
checkpoint used here was fine-tuned on personal data, runs on a CPU and stays on the customer's
machine, as a gateway's detector must. This script downloads it at a fixed revision, runs it on
the 3,000 batches of ``lab.gateway.examples.batches()`` one request at a time, and stores every span
it finds with a score of at least ``FLOOR`` in ``data/fixtures/06/ner-gliner-pii.json``. The lesson
reads that file and needs neither the model nor the network; it chooses its threshold above the
floor. On four CPU cores it needs about one second per batch.

    HF_HUB_DISABLE_XET=1 uv run --with gliner --with protobuf python scripts/record_chapter06_ner.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lab.gateway import examples as gx
from lab.gateway.ner import FLOOR, KIND_OF, LABELS, MODEL, NER_FILE, REVISION


def spans_of(model, text: str) -> list[list[int]]:
    """[start, end, label index, score in thousandths] for every span, offsets into ``text``."""
    out, pos = [], 0
    for part in text.split("\n\n"):  # one request at a time: the model reads 384 words at most
        start = text.index(part, pos)
        pos = start + len(part)
        if not part.strip():
            continue
        for e in model.predict_entities(part, list(LABELS), threshold=FLOOR):
            out.append([start + e["start"], start + e["end"], LABELS.index(e["label"]),
                        round(e["score"] * 1000)])  # fmt: skip
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batches", type=int, default=gx.BATCHES)
    args = parser.parse_args()

    from gliner import GLiNER

    model = GLiNER.from_pretrained(MODEL, revision=REVISION)
    started = time.time()
    rows = []
    for i, b in enumerate(gx.batches(args.batches)):
        rows.append(spans_of(model, b.text))
        if i % 100 == 99:
            print(f"{i + 1} batches, {time.time() - started:.0f} s", flush=True)
    data = {
        "meta": {
            "synthetic": False,
            "input": "generated installer batches (synthetic), seeds 0 to n-1 of make_batch",
            "model": MODEL,
            "revision": REVISION,
            "labels": list(LABELS),
            "kinds": [KIND_OF[label] for label in LABELS],
            "floor": FLOOR,
            "seconds": round(time.time() - started),
            "row": "start, end, label index, score in thousandths",
        },
        "batches": rows,
    }
    Path(NER_FILE).write_text(json.dumps(data, separators=(",", ":")) + "\n")
    print(f"wrote {NER_FILE}: {len(rows)} batches, {sum(map(len, rows))} spans")


if __name__ == "__main__":
    main()
