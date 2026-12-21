"""Personal data in the customer's text, for the data pipeline: the batches and the detector of
chapter 06.

The installer batches with their ground truth and the rule-based detector were built for the
gateway of lesson 06.12 (``lab.gateway.batches``), where they decide what reaches a model provider.
Chapter 08 asks the same of training data: what may go into a corpus. This module names them for
the pipeline; the code lives in one place, so a change to a pattern changes both measurements.
To change the detector's list of names, change ``lab.gateway.batches.GAZETTEER``.
"""

from lab.gateway.batches import (
    FIRST,
    FORMAT_VARIANTS,
    GAZETTEER,
    LAST,
    OTHER_FIRST,
    OTHER_LAST,
    PATTERNS,
    TITLES,
    TYPES,
    Batch,
    Span,
    _digits,
    _person,
    false_redactions,
    make_batch,
    name_form,
    name_recall_by_form,
    recall_by_kind,
    redact,
    redact_spans,
    variant_caught,
)

__all__ = [
    "FIRST",
    "FORMAT_VARIANTS",
    "GAZETTEER",
    "LAST",
    "OTHER_FIRST",
    "OTHER_LAST",
    "PATTERNS",
    "TITLES",
    "TYPES",
    "Batch",
    "Span",
    "_digits",
    "_person",
    "false_redactions",
    "make_batch",
    "name_form",
    "name_recall_by_form",
    "recall_by_kind",
    "redact",
    "redact_spans",
    "variant_caught",
]
