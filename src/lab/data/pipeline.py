"""The data pipeline as one function: the domain text as chapter 08 decides to train on it.

The steps, in order, each one measured in its own lesson:

1. **Deduplicate** (lesson 08.7): MinHash candidates, removed only when their exact Jaccard
   similarity to a kept document is at least ``dedup.THRESHOLD``. Digits stay as they are:
   FineWeb's number normalization would merge tickets that differ only in their facts.
2. **Redact** (lesson 08.8): the support tickets go through the detector. The generator's
   tickets name no person; what they hold is the serial number of an end customer's unit, which
   the detector replaces in every one of them. Real tickets also hold names, addresses and phone
   numbers, which is why lesson 08.8 measures the detector on the installer batches. Manuals,
   bulletins, policies and workflows hold no personal data and stay as written.
3. **Check for contamination** (lesson 08.9): a document that contains an agent request or a
   question of the customer's tests is dropped. The customer's held-out documents share
   templates with every company's documents; that overlap is reported, not removed, and the
   runs report the loss on the facts separately (lesson 08.11).

The web text needs none of this here: FineWeb deduplicated and filtered it, and lesson 08.6
found no copies left in the sample. The tokenizer is the lab's, trained on the web text of the
sample, the same for every run of a comparison.

>>> report = domain_pipeline(range(1, 3)).report
>>> report["documents"] > report["kept"] > 0
True
"""

from __future__ import annotations

import collections
from dataclasses import dataclass

from lab.customer import make_customer
from lab.data import contamination, dedup, pii


@dataclass
class DomainText:
    texts: list[str]
    kinds: list[str]
    report: dict


def domain_pipeline(seeds) -> DomainText:
    """The domain text of the companies with these seeds, deduplicated, redacted and checked."""
    docs = [d for s in seeds for d in make_customer(s).documents]
    before = collections.Counter(d.kind for d in docs)
    keep = dedup.keep_one([d.text for d in docs])
    docs = [docs[i] for i in keep]
    texts = [pii.redact(d.text) if d.kind == "ticket" else d.text for d in docs]
    redacted = sum(t != d.text for t, d in zip(texts, docs))
    items = [it for it in contamination.test_items() if it.suite != "documents"]
    index = contamination.Index(items, 13)
    clean = [i for i, t in enumerate(texts) if not index.flagged(t)]
    kinds = [docs[i].kind for i in clean]
    after = collections.Counter(kinds)
    report = {
        "documents": sum(before.values()),
        "kept": len(clean),
        "by_kind": {k: (after[k], before[k]) for k in before},
        "after_dedup": len(docs),
        "tickets_changed_by_redaction": redacted,
        "dropped_for_contamination": len(docs) - len(clean),
    }
    return DomainText([texts[i] for i in clean], kinds, report)
