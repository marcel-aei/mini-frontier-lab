"""Merging models by arithmetic on their weights (lesson 10.11).

Two models fine-tuned from the same start differ by a *task vector*: the difference of their
weights. Walking along the straight line between two such models, and a little beyond, trades
what one learned against what the other kept. ``line`` measures that walk on the chapter's
validation and test tickets and on held-out FineWeb-Edu, and ``scripts/merge_chapter10.py`` records it
in ``data/fixtures/10/merge.json``.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from lab.posttrain import cards as C
from lab.posttrain import train as T

PATH = T.RUNS_DIR / "merge.json"
LINES = {  # (from, to): the mixing weights lam of the model to
    ("base-s0", "sft-anthropic"): (0.0, 0.25, 0.5, 0.75, 1.0),
    ("base-s0", "grpo"): (0.0, 0.25, 0.5, 0.75, 1.0),
    ("sft-anthropic", "grpo"): (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
}


def interpolate(a: dict, b: dict, lam: float) -> dict:
    """``(1 - lam) * a + lam * b`` for every float tensor; ``lam`` above 1 extrapolates."""
    raise NotImplementedError


def line(a: str, b: str, lams, cards=None, val=None) -> list[dict]:
    """Success, web bits per token and KL from ``a`` along the line from model ``a`` to ``b``:
    success on the validation cards (``k_val``), where a weight is chosen, and on the test
    cards (``k``), where the chosen weight is reported."""
    raise NotImplementedError


def record() -> dict:
    raise NotImplementedError


def best(rows: list[dict]) -> dict:
    raise NotImplementedError


def as_arrays(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raise NotImplementedError
