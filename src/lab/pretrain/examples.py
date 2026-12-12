"""The measurements of chapter 09's lessons, from the recorded runs in ``data/fixtures/09``.

Comparisons between two runs are paired: both runs are scored on the same 256 validation
windows, and the 95 percent interval of the difference in bits per byte comes from resampling
the windows (bootstrap, 2,000 draws). That interval covers the noise of the data a model is
measured on. The noise of training itself (another seed) is measured where two seeds exist and
reported next to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lab.core import viz
from lab.pretrain import runs as R
from lab.pretrain import scaling
from lab.pretrain import train as T


def record(name: str) -> T.Record:
    raise NotImplementedError


def final_bpb(rec: T.Record) -> float:
    raise NotImplementedError


@dataclass(frozen=True)
class Difference:
    """``a - b`` in bits per byte on the same windows, with a bootstrap interval."""

    a: str
    b: str
    diff: float
    low: float
    high: float

    @property
    def clear(self) -> bool:
        """The interval excludes zero."""
        raise NotImplementedError

    def __str__(self) -> str:
        raise NotImplementedError


def paired(a: T.Record, b: T.Record, draws: int = 2000, seed: int = 0) -> Difference:
    raise NotImplementedError


# --- 09.1 optimizers ---------------------------------------------------------------------------


def optimizer_sweep() -> dict[str, list[tuple[float, T.Record]]]:
    raise NotImplementedError


def best(rows: list[tuple[float, T.Record]]) -> tuple[float, T.Record]:
    raise NotImplementedError


# --- 09.2 stability and schedules ------------------------------------------------------------


def stability_sweep() -> dict[str, list[tuple[float, T.Record]]]:
    raise NotImplementedError


def schedule_runs() -> dict[str, dict[int, T.Record]]:
    raise NotImplementedError


def wsd_curve(n: int) -> tuple[list[int], list[float]]:
    """A WSD branch's validation curve: the long run up to the branch, then the branch."""
    raise NotImplementedError


# --- 09.3 scaling ------------------------------------------------------------------------------


def iso_points(budget: float) -> list[scaling.Point]:
    raise NotImplementedError


def valleys(budgets=R.BUDGETS) -> list[scaling.Valley]:
    raise NotImplementedError


def colors() -> list[str]:
    raise NotImplementedError


# --- 09.1 the shape of an update -------------------------------------------------------------


def gradient_spectra(model, x, y, name: str = "blocks.1.mlp.up.weight") -> dict[str, np.ndarray]:
    """The singular values (largest first, divided by the largest) of one block matrix's
    gradient on a batch, and of the update AdamW and Muon would make from it on a first step:
    AdamW's first step is the sign of the gradient, Muon's the orthogonalized gradient."""
    raise NotImplementedError


# --- 09.4 experts ------------------------------------------------------------------------------


def expert_loads(rec: T.Record, tokens, seq: int = 256, rows: int = 32) -> np.ndarray:
    """The share of routed tokens each expert receives, per layer ``(layers, experts)``, over
    the first ``rows`` windows of ``tokens``."""
    raise NotImplementedError


# --- 09.6 context ------------------------------------------------------------------------------


def recall_table() -> dict[str, list[dict]]:
    """Recorded recall per model and length (``scripts/record_chapter09.py``)."""
    raise NotImplementedError


def context_table() -> dict[str, dict]:
    """Recorded copy test and loss by position per model (``scripts/record_chapter09.py``)."""
    raise NotImplementedError


def mean_interval(values, draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of ``values`` (one per window or trial) with a 95 percent bootstrap interval."""
    raise NotImplementedError


def core_gpt2() -> dict:
    """The lab's CORE port on GPT-2 against nanochat's numbers (``scripts/check_core_gpt2.py``)."""
    raise NotImplementedError


def core_cpu() -> dict[str, dict]:
    """CORE of four CPU models on the same items (``scripts/record_chapter09.py``)."""
    raise NotImplementedError


def position_curve(name: str, length: int = 1024) -> np.ndarray:
    """Bits per token at each eighth of the recorded windows: rows of mean, low, high."""
    raise NotImplementedError


def position_rise(
    name: str, length: int = 1024, other: str | None = None
) -> tuple[float, float, float]:
    """Last quarter minus first quarter of the window, per window, with a bootstrap interval;
    with ``other``, the difference of the two models' whole-window loss on the same windows."""
    raise NotImplementedError


def contamination() -> tuple[str, dict[str, tuple[int, int]]]:
    """13-gram overlap of every CORE item with the shard's training documents: the share of items
    that share at least one 13-gram, with its 95 percent interval, and per task with any such
    item, how many share one and how many share at least half of theirs."""
    raise NotImplementedError


T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}  # Student's t, two-sided 95 percent


def across_seeds(a: str, b: str, seeds=(0, 1, 2), key: str = "val_bpb") -> tuple[float, ...]:
    """``a`` minus ``b`` on the final ``key``, paired by seed: the mean over the seeds and its
    95 percent t-interval. With three seeds the interval is wide; it is honest about that."""
    raise NotImplementedError


def _final(name: str, key: str) -> float:
    raise NotImplementedError
