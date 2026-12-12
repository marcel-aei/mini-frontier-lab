"""A two-tower embedding model, trained contrastively in NumPy on a CPU.

Two encoders, one for questions and one for documents, map text to vectors of length 1. Training
pulls each question towards the chunk that answers it and pushes it away from every other chunk
in the batch (in-batch negatives). The loss is InfoNCE: a cross-entropy over the similarities of
one question with all chunks of the batch, where the right chunk is the correct class.

The towers here are deliberately small: hashed word and word-pair counts, one linear layer each.
Frontier embedding models put a transformer in each tower and train on billions of pairs; the
objective is the same.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from lab.search.text import tokenize

N_FEATURES = 2**14
N_DIMS = 64


def _bucket(term: str) -> tuple[int, float]:
    raise NotImplementedError("_bucket: not written yet")


def features(texts: Sequence[str]) -> np.ndarray:
    """Hashed counts of words and word pairs, one row per text, rows of length 1."""
    raise NotImplementedError("features: Hashed counts of words and word pairs, one row per text, rows of length 1")


def _normalize(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    raise NotImplementedError("_normalize: not written yet")


@dataclass
class TwoTower:
    seed: int = 0
    tau: float = 0.05  # temperature of the softmax over similarities
    w_query: np.ndarray = field(init=False, repr=False)
    w_doc: np.ndarray = field(init=False, repr=False)
    losses: list[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        raise NotImplementedError("__post_init__: not written yet")

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError("encode_queries: not written yet")

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError("encode_documents: not written yet")

    def loss_and_grads(self, xq: np.ndarray, xd: np.ndarray, same: np.ndarray | None = None):
        """InfoNCE over a batch where row ``i`` of ``xq`` belongs to row ``i`` of ``xd``.

        ``same[i, j]`` marks a chunk ``j`` that is the same chunk as ``i``: it is not counted as
        a negative of question ``i`` (a false negative)."""
        raise NotImplementedError("loss_and_grads: InfoNCE over a batch where row ``i`` of ``xq`` belongs to row ``i`` of ``xd``")

    def fit(
        self,
        pairs: Sequence[tuple[str, str]],
        epochs: int = 8,
        batch: int = 128,
        lr: float = 0.01,
        groups: Sequence[str] | None = None,
        mask_false_negatives: bool = False,
    ) -> TwoTower:
        """Train on (question, chunk) pairs with Adam. Deterministic for a given seed.

        With ``groups`` (one key per pair), pairs with the same key are put into the same batch,
        so that the other chunks of a batch are near misses (hard negatives). With
        ``mask_false_negatives``, a chunk that occurs twice in a batch is not a negative of
        itself."""
        raise NotImplementedError("fit: Train on (question, chunk) pairs with Adam. Deterministic for a given seed")
