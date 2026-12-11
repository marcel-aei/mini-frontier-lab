"""Quality filtering: an expensive judge's verdicts distilled into a cheap classifier.

FineWeb-Edu asked Llama-3-70B to score 450,000 pages from 0 to 5 for their educational value,
then trained a small classifier on those scores and ran the classifier over 15 trillion tokens;
the large model could not have read them all. This module does the same at the size of a CPU:
a linear model over hashed words and word pairs of a page's first 1,500 characters (the part
the judge saw), trained with logistic loss to predict a score of 3 or more. The reference
classifier instead puts a regression head on a frozen embedding model (Snowflake arctic-embed-m);
its published numbers are in ``REFERENCE``.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np
import regex
import torch
import torch.nn.functional as F

from lab.data.web import EDU_THRESHOLD, WebDoc

WORD = regex.compile(r"\p{L}+|\p{N}+")
BUCKETS = 1 << 18
JUDGE_CHARS = 1_500  # the judge saw this much of each page

# The FineWeb-Edu classifier's confusion matrix on 46,867 held-out pages (rows: the judge's
# score 0-5, columns: the classifier's), from its model card.
REFERENCE_CONFUSION = np.array(
    [
        [2791, 2858, 45, 0, 0, 0],
        [919, 22343, 3180, 69, 1, 0],
        [3, 3225, 6330, 757, 7, 0],
        [1, 66, 1473, 1694, 173, 0],
        [0, 4, 98, 420, 283, 2],
        [0, 0, 18, 85, 21, 1],
    ]
)


def features(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Hashed lowercase words and word pairs of the first 1,500 characters: indices and
    log-scaled counts, normalized to length one."""
    words = [w.lower() for w in WORD.findall(text[:JUDGE_CHARS])]
    grams = words + [f"{a} {b}" for a, b in zip(words, words[1:])]
    counts: dict[int, int] = {}
    for g in grams:
        h = zlib.crc32(g.encode("utf-8")) % BUCKETS
        counts[h] = counts.get(h, 0) + 1
    idx = np.fromiter(counts.keys(), dtype=np.int64, count=len(counts))
    val = np.log1p(np.fromiter(counts.values(), dtype=np.float32, count=len(counts)))
    return idx, val / (np.linalg.norm(val) + 1e-9)


def design_matrix(docs: tuple[WebDoc, ...] | list[str]) -> torch.Tensor:
    """One sparse row of features per page."""
    rows, cols, vals = [], [], []
    for i, d in enumerate(docs):
        idx, val = features(d if isinstance(d, str) else d.text)
        rows.append(np.full(len(idx), i))
        cols.append(idx)
        vals.append(val)
    index = torch.from_numpy(np.stack([np.concatenate(rows), np.concatenate(cols)]))
    values = torch.from_numpy(np.concatenate(vals))
    shape = (len(docs), BUCKETS)
    return torch.sparse_coo_tensor(index, values, shape, check_invariants=False).coalesce()


@dataclass
class Classifier:
    weight: torch.Tensor
    bias: float
    threshold: float = 0.0  # on the logit; chosen on a validation split

    def logits(self, docs) -> np.ndarray:
        x = design_matrix(docs)
        return (torch.sparse.mm(x, self.weight[:, None]).squeeze(1) + self.bias).numpy()

    def keep(self, docs) -> np.ndarray:
        return self.logits(docs) >= self.threshold


def fit(
    docs: tuple[WebDoc, ...], steps: int = 200, lr: float = 0.05, l2: float = 1e-5
) -> Classifier:
    """Logistic regression on 'score >= 3', full batch with Adam."""
    x = design_matrix(docs)
    y = torch.tensor([float(d.edu) for d in docs])
    w = torch.zeros(BUCKETS, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.Adam([w, b], lr=lr)
    for _ in range(steps):
        z = torch.sparse.mm(x, w[:, None]).squeeze(1) + b
        loss = F.binary_cross_entropy_with_logits(z, y) + l2 * (w * w).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return Classifier(w.detach(), b.item())


def best_threshold(logits: np.ndarray, labels: np.ndarray) -> float:
    """The logit threshold with the highest F1 on these pages."""
    best, out = -1.0, 0.0
    for t in np.unique(logits):
        f = f1(labels, logits >= t)
        if f > best:
            best, out = f, float(t)
    return out


def train_classifier(docs: tuple[WebDoc, ...], val_frac: float = 0.2, seed: int = 0) -> Classifier:
    """Fit on most of the pages, choose the threshold on the rest, never on the test set."""
    order = np.random.default_rng(seed).permutation(len(docs))
    n_val = int(len(docs) * val_frac)
    val = tuple(docs[i] for i in order[:n_val])
    fit_on = tuple(docs[i] for i in order[n_val:])
    clf = fit(fit_on)
    clf.threshold = best_threshold(clf.logits(val), np.array([d.edu for d in val]))
    return clf


# --- metrics ---------------------------------------------------------------------------------


def counts(labels: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    labels, pred = np.asarray(labels, bool), np.asarray(pred, bool)
    return {
        "tp": int((labels & pred).sum()),
        "fp": int((~labels & pred).sum()),
        "fn": int((labels & ~pred).sum()),
        "tn": int((~labels & ~pred).sum()),
    }


def f1(labels: np.ndarray, pred: np.ndarray) -> float:
    c = counts(labels, pred)
    return 2 * c["tp"] / max(1, 2 * c["tp"] + c["fp"] + c["fn"])


def f1_interval(labels, pred, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 percent bootstrap interval of F1 over pages."""
    labels, pred = np.asarray(labels, bool), np.asarray(pred, bool)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    tp = (labels[idx] & pred[idx]).sum(1)
    wrong = (labels[idx] ^ pred[idx]).sum(1)
    scores = 2 * tp / np.maximum(1, 2 * tp + wrong)
    return float(np.quantile(scores, 0.025)), float(np.quantile(scores, 0.975))


def reference_binary(threshold: int = EDU_THRESHOLD) -> dict[str, float]:
    """The reference classifier as a binary filter at ``threshold``, from its confusion matrix:
    the kept class alone, and the average over both classes (the number on its model card)."""
    m = REFERENCE_CONFUSION
    tp = m[threshold:, threshold:].sum()
    fn = m[threshold:, :threshold].sum()
    fp = m[:threshold, threshold:].sum()
    tn = m[:threshold, :threshold].sum()
    f1_pos = 2 * tp / (2 * tp + fp + fn)
    f1_neg = 2 * tn / (2 * tn + fp + fn)
    return {
        "n": int(m.sum()),
        "positives": int(tp + fn),
        "precision": tp / (tp + fp),
        "recall": tp / (tp + fn),
        "f1": f1_pos,
        "f1_macro": (f1_pos + f1_neg) / 2,
    }
