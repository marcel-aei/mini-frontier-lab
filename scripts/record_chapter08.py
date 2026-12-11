"""Records how Qwen's tokenizer counts the texts of chapter 08, for lesson 08.2.

The open-weight candidates of chapter 10 bring their own tokenizer, Qwen3.5's byte-level BPE
with about 248,000 tokens. This script downloads its ``tokenizer.json`` at a fixed revision and
stores the token count of every text the lesson compares, plus the pieces of a few strings, in
``data/fixtures/08/qwen-tokens.json``; the lesson reads that file and needs neither the network
nor the ``tokenizers`` package:

    uv run --with tokenizers python scripts/record_chapter08.py
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from lab.data import contamination, pii
from lab.data.web import DATA_DIR, customer_texts, split, web_sample

REPO = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
EXAMPLES = (
    "E-822 Outdoor sensor open circuit",
    "SN-AC35-LUM-43109",
    "The warranty covers 5 years; returns within 30 days.",
    "Phone +49 35 8583 9894",
    "4821 and 4812",
    "Wärmepumpe mit Kältemittel R290",
)


def texts() -> dict[str, list[str]]:
    """The texts the lesson counts, by kind (the same lists ``lab.data.examples`` builds)."""
    _, web_test = split(web_sample())
    agent = [it.text for it in contamination.test_items() if it.suite == "agent"]
    return {
        "web": [d.text for d in web_test[:200]],
        "documents": customer_texts(),
        "agent": agent,
        "batches": [pii.make_batch(s).text for s in range(20)],
    }


def main() -> None:
    from tokenizers import Tokenizer

    cache = Path("/tmp/qwen-tokenizer.json")
    if not cache.exists():
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/tokenizer.json"
        urllib.request.urlretrieve(url, cache)
    tok = Tokenizer.from_file(str(cache))
    spec = json.loads(cache.read_text(encoding="utf-8"))
    out = {
        "synthetic": False,
        "tokenizer": f"https://huggingface.co/{REPO}",
        "revision": REVISION,
        "vocab": tok.get_vocab_size(),
        "pattern": spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
        "note": "token counts of the texts of lesson 08.2; the texts themselves are rebuilt "
        "from the web sample and the generator",
        "counts": {
            kind: [len(tok.encode(t, add_special_tokens=False).ids) for t in items]
            for kind, items in texts().items()
        },
        "pieces": {s: tok.encode(s, add_special_tokens=False).tokens for s in EXAMPLES},
    }
    (DATA_DIR / "qwen-tokens.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print({k: sum(v) for k, v in out["counts"].items()})


if __name__ == "__main__":
    main()
