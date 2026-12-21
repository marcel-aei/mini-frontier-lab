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
    raise NotImplementedError
