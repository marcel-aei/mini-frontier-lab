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
    h = zlib.crc32(term.encode("utf-8"))
    return h % N_FEATURES, (1.0 if (h >> 20) & 1 else -1.0)


def features(texts: Sequence[str]) -> np.ndarray:
    """Hashed counts of words and word pairs, one row per text, rows of length 1."""
    x = np.zeros((len(texts), N_FEATURES), dtype=np.float32)
    for row, text in enumerate(texts):
        words = tokenize(text)
        for term in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
            i, sign = _bucket(term)
            x[row, i] += sign
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)
    return x


def _normalize(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norm = np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-6)
    return m / norm, norm


@dataclass
class TwoTower:
    seed: int = 0
    tau: float = 0.05  # temperature of the softmax over similarities
    w_query: np.ndarray = field(init=False, repr=False)
    w_doc: np.ndarray = field(init=False, repr=False)
    losses: list[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        w = rng.normal(0, 1 / np.sqrt(N_DIMS), (N_FEATURES, N_DIMS)).astype(np.float32)
        # Both towers start as the same random projection: before training, the model is a
        # compressed bag of words and finds only shared words.
        self.w_query, self.w_doc = w.copy(), w.copy()

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        return _normalize(features(texts) @ self.w_query)[0]

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return _normalize(features(texts) @ self.w_doc)[0]

    def loss_and_grads(self, xq: np.ndarray, xd: np.ndarray, same: np.ndarray | None = None):
        """InfoNCE over a batch where row ``i`` of ``xq`` belongs to row ``i`` of ``xd``.

        ``same[i, j]`` marks a chunk ``j`` that is the same chunk as ``i``: it is not counted as
        a negative of question ``i`` (a false negative)."""
        q, q_norm = _normalize(xq @ self.w_query)
        d, d_norm = _normalize(xd @ self.w_doc)
        s = q @ d.T / self.tau
        if same is not None:
            s = np.where(same & ~np.eye(len(q), dtype=bool), -1e9, s)
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        n = len(q)
        loss = float(-np.log(p[np.arange(n), np.arange(n)] + 1e-12).mean())
        ds = p.copy()
        ds[np.arange(n), np.arange(n)] -= 1
        ds /= n * self.tau
        dq, dd = ds @ d, ds.T @ q
        # back through the normalization: remove the component along the vector
        dq = (dq - q * (dq * q).sum(axis=1, keepdims=True)) / q_norm
        dd = (dd - d * (dd * d).sum(axis=1, keepdims=True)) / d_norm
        return loss, xq.T @ dq, xd.T @ dd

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
        rng = np.random.default_rng(self.seed + 1)
        xq_all = features([q for q, _ in pairs])
        xd_all = features([d for _, d in pairs])
        doc_ids = np.unique([d for _, d in pairs], return_inverse=True)[1]
        state = [np.zeros_like(self.w_query) for _ in range(4)]  # Adam moments
        step = 0
        for _ in range(epochs):
            order = rng.permutation(len(pairs))
            if groups is not None:
                keys = sorted(set(groups))
                rank = dict(zip(keys, rng.permutation(len(keys)), strict=True))
                order = order[np.argsort([rank[groups[i]] for i in order], kind="stable")]
            for start in range(0, len(order) - batch + 1, batch):
                idx = order[start : start + batch]
                same = doc_ids[idx][:, None] == doc_ids[idx][None, :]
                mask = same if mask_false_negatives else None
                loss, gq, gd = self.loss_and_grads(xq_all[idx], xd_all[idx], mask)
                self.losses.append(loss)
                step += 1
                for j, (w, g) in enumerate(((self.w_query, gq), (self.w_doc, gd))):
                    m, v = state[2 * j], state[2 * j + 1]
                    m *= 0.9
                    m += 0.1 * g
                    v *= 0.999
                    v += 0.001 * g * g
                    m_hat, v_hat = m / (1 - 0.9**step), v / (1 - 0.999**step)
                    w -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        return self
