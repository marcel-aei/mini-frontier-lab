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
    raise NotImplementedError


def design_matrix(docs: tuple[WebDoc, ...] | list[str]) -> torch.Tensor:
    """One sparse row of features per page."""
    raise NotImplementedError


@dataclass
class Classifier:
    weight: torch.Tensor
    bias: float
    threshold: float = 0.0  # on the logit; chosen on a validation split

    def logits(self, docs) -> np.ndarray:
        raise NotImplementedError

    def keep(self, docs) -> np.ndarray:
        raise NotImplementedError


def fit(
    docs: tuple[WebDoc, ...], steps: int = 200, lr: float = 0.05, l2: float = 1e-5
) -> Classifier:
    """Logistic regression on 'score >= 3', full batch with Adam."""
    raise NotImplementedError


def best_threshold(logits: np.ndarray, labels: np.ndarray) -> float:
    """The logit threshold with the highest F1 on these pages."""
    raise NotImplementedError


def train_classifier(docs: tuple[WebDoc, ...], val_frac: float = 0.2, seed: int = 0) -> Classifier:
    """Fit on most of the pages, choose the threshold on the rest, never on the test set."""
    raise NotImplementedError


# --- metrics ---------------------------------------------------------------------------------


def counts(labels: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    raise NotImplementedError


def f1(labels: np.ndarray, pred: np.ndarray) -> float:
    raise NotImplementedError


def f1_interval(labels, pred, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95 percent bootstrap interval of F1 over pages."""
    raise NotImplementedError


def reference_binary(threshold: int = EDU_THRESHOLD) -> dict[str, float]:
    """The reference classifier as a binary filter at ``threshold``, from its confusion matrix:
    the kept class alone, and the average over both classes (the number on its model card)."""
    raise NotImplementedError
