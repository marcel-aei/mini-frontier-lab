"""Recall@k against ground truth, with the interval that says how sure it is.

Each question has one chunk that answers it. Recall@k is the share of questions whose chunk is
among the first ``k`` results: what a model reading the top ``k`` could answer at best.
"""

from __future__ import annotations

from collections.abc import Sequence

from lab.customer import Question


def hits(
    questions: Sequence[Question], rankings: Sequence[Sequence[str]], k: int = 10
) -> list[bool]:
    """Per question: is its answering chunk (the last gold chunk) in the top ``k``?"""
    raise NotImplementedError("hits: Per question: is its answering chunk (the last gold chunk) in the top ``k``?")


def recall_at_k(
    questions: Sequence[Question], rankings: Sequence[Sequence[str]], k: int = 10
) -> tuple[int, int]:
    """``(found, n)``, ready for ``lab.core.stats.share``."""
    raise NotImplementedError("recall_at_k: ``(found, n)``, ready for ``lab.core.stats.share``")


def by_kind(
    questions: Sequence[Question], rankings: Sequence[Sequence[str]], k: int = 10
) -> dict[str, tuple[int, int]]:
    raise NotImplementedError("by_kind: not written yet")
