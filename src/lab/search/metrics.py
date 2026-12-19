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
    return [q.gold[-1] in list(r)[:k] for q, r in zip(questions, rankings, strict=True)]


def recall_at_k(
    questions: Sequence[Question], rankings: Sequence[Sequence[str]], k: int = 10
) -> tuple[int, int]:
    """``(found, n)``, ready for ``lab.core.stats.share``."""
    found = hits(questions, rankings, k)
    return sum(found), len(found)


def by_kind(
    questions: Sequence[Question], rankings: Sequence[Sequence[str]], k: int = 10
) -> dict[str, tuple[int, int]]:
    out: dict[str, list[bool]] = {}
    for q, hit in zip(questions, hits(questions, rankings, k), strict=True):
        out.setdefault(q.kind, []).append(hit)
    return {kind: (sum(h), len(h)) for kind, h in out.items()}
