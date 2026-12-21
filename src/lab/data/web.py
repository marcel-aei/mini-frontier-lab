"""The web sample of chapter 08 and the customer's text, the two sources of the lab's data.

The web sample is a recording: 10,000 pages drawn with a seed from the FineWeb-Edu annotations
(``scripts/sample_chapter08.py``), each with the educational score Llama-3-70B gave its first
1,500 characters. These pages already passed FineWeb's filters (URL list, language ID, the
Gopher and C4 rules) and its deduplication within each crawl; FineWeb-Edu keeps those with a
score of 3 or more. Texts are cut at 6,000 characters. The data are real web text, not
synthetic.

The customer's text is synthetic: the documents of the company with seed 0, which stay held out
as in chapter 07, and those of other companies from the same generator.
"""

from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from functools import cache

import numpy as np

from lab.core.config import FIXTURES_DIR
from lab.customer import make_customer

DATA_DIR = FIXTURES_DIR / "08"
CUSTOMER_SEED = 0
EDU_THRESHOLD = 3  # FineWeb-Edu keeps pages with a score of 3 or more
SAMPLE_DOCS = 10_000


@dataclass(frozen=True)
class WebDoc:
    id: str
    url: str
    dump: str  # the Common Crawl snapshot
    score: int  # educational score 0-5 from Llama-3-70B
    chars: int  # length of the page before the cut
    text: str

    @property
    def edu(self) -> bool:
        return self.score >= EDU_THRESHOLD


@cache
def _load(n: int) -> tuple[WebDoc, ...]:
    out = []
    with gzip.open(DATA_DIR / "web-sample.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            out.append(WebDoc(**json.loads(line)))
            if len(out) == n:
                break
    return tuple(out)


def web_sample(n: int | None = None) -> tuple[WebDoc, ...]:
    """The first ``n`` pages of the sample, all 10,000 by default."""
    return _load(n if n is not None else SAMPLE_DOCS)


def split(docs: tuple[WebDoc, ...], test_frac: float = 0.2, seed: int = 0):
    """A seeded split into training and test pages."""
    order = np.random.default_rng(seed).permutation(len(docs))
    n_test = int(len(docs) * test_frac)
    test = tuple(docs[i] for i in sorted(order[:n_test]))
    train = tuple(docs[i] for i in sorted(order[n_test:]))
    return train, test


def customer_texts(seeds: range | list[int] | None = None) -> list[str]:
    """The documents of the customers with these seeds; default: the customer itself."""
    seeds = [CUSTOMER_SEED] if seeds is None else seeds
    return [d.text for s in seeds for d in make_customer(s).documents]
