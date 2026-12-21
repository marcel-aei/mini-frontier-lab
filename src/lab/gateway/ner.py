"""A local named-entity model as the gateway's detector, from its recorded output (lesson 06.13).

GLiNER (arXiv 2311.08526) reads a text together with the kinds to look for, given as plain-text
labels, and returns spans with a score. The PII checkpoint ``MODEL`` runs on a CPU, so it can sit
inside the gateway on the customer's side. ``scripts/record_chapter06_ner.py`` ran it once on the
installer batches and stored every span with a score of at least ``FLOOR``; ``spans`` reads them
back, above a chosen threshold, so that lessons and tests need neither the model nor the network.
"""

from __future__ import annotations

import json
from functools import cache

from lab.core.config import FIXTURES_DIR
from lab.gateway.pii import Span

MODEL = "urchade/gliner_multi_pii-v1"
REVISION = "1fcf13e85f4eef5394e1fcd406cf2ca9ea82351d"
LABELS = ("person", "street address", "postal code", "phone number", "email", "serial number")
KIND_OF = {
    "person": "NAME",
    "street address": "STREET",
    "postal code": "POSTCODE",
    "phone number": "PHONE",
    "email": "EMAIL",
    "serial number": "SERIAL",
}
FLOOR = 0.3  # the lowest score recorded; a lesson chooses its threshold above it
THRESHOLD = 0.5  # GLiNER's default
NER_FILE = FIXTURES_DIR / "06" / "ner-gliner-pii.json"


@cache
def recording() -> dict:
    return json.loads(NER_FILE.read_text())


def spans(batch: int, threshold: float = THRESHOLD, kinds: tuple[str, ...] = ()) -> list[Span]:
    """The model's spans in batch number ``batch`` (seed of ``make_batch``) with a score of at
    least ``threshold``; only those of ``kinds`` if given."""
    if threshold < FLOOR:
        raise ValueError(f"spans below {FLOOR} were not recorded")
    rows = recording()["batches"][batch]
    out = [Span(a, b, KIND_OF[LABELS[k]], "ner") for a, b, k, score in rows
           if score >= threshold * 1000]  # fmt: skip
    return [s for s in out if not kinds or s.kind in kinds]
