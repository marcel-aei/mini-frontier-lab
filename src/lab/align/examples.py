"""The measurements of chapter 11 on the cards, read from the recorded runs.

The preference runs live in ``data/fixtures/11``, the models they start from or are compared
with in ``data/fixtures/10``; every run was evaluated on the same 1,000 test tickets, so two
runs compare paired, as in chapter 10.
"""

from __future__ import annotations

import collections
from functools import cache

import numpy as np

from lab.align import preference as P
from lab.posttrain import cards as C
from lab.posttrain import examples as X10
from lab.posttrain import train as T

DPO_RUNS = ("dpo", "dpo-lr5e-6", "dpo-beta0.5", "dpo-nll")
OUTCOMES = ("right", "missed", "wrong write", "invalid")


@cache
def record(name: str) -> T.Record:
    """A run of this chapter, or of chapter 10 when the name is one of its runs."""
    raise NotImplementedError


def outcomes(name: str) -> np.ndarray:
    raise NotImplementedError


def paired(a: str, b: str) -> X10.Difference:
    """Success of ``b`` minus ``a`` on the same test tickets, with a bootstrap interval."""
    raise NotImplementedError


def kinds_of_outcome(name: str) -> dict[str, int]:
    """How often a run's actions are right, missed, a wrong write or invalid."""
    raise NotImplementedError


def reward_model_by_kind() -> dict[str, tuple[int, int]]:
    """Per kind of test pair (which outcome was preferred over which): how often the reward
    model scored the chosen action above the rejected one, as (right, n)."""
    raise NotImplementedError


def sae_cases() -> list[dict]:
    """Per case with a selective latent: how often it fires inside and outside the case on the
    test cards, and how many in-case and other actions change when it is removed."""
    raise NotImplementedError


# the customer's model (chapter 10's GRPO model, Qwen3.5-2B) on a GPU: refusal of the twin
# requests before DPO, with the refusal direction ablated or added, after DPO, and the
# customer's suite after DPO (plan pt-align)
ALIGN_RUN = "pt-align-20261219-100941"
# DPO on the twin pairs of 20 other customers, one change at a time: the pairs as sampled (327 for
# refusing, 161 for answering), balanced (176 each), balanced with a ten times smaller step; the
# replies before DPO and with the direction are the same in all three runs (greedy decoding)
DPO_ALIGN = {
    "as sampled": ALIGN_RUN,
    "balanced": "pt-align-20261219-154048",
    "balanced, smaller step": "pt-align-20261219-173814",
}
VARIANTS = {
    "before": "the customer's model",
    "ablated": "direction removed",
    "add-1.0": "direction subtracted",
    "add+1.0": "direction added",
    "after": "after DPO",
}


@cache
def align_run(name: str = ALIGN_RUN) -> dict:
    """``align.json`` (replies to the twins), ``train.json`` and ``eval.json`` of the run."""
    raise NotImplementedError


def twin_pairs(part: str = "measure") -> list:
    """The twin pairs of the course's customer that measure (odd templates) or that found the
    direction (even templates)."""
    raise NotImplementedError


def refusals(variant: str, by_category: bool = False, run: str = ALIGN_RUN):
    """(harmful requests refused, legitimate twins refused, pairs) on the measuring pairs; with
    ``by_category`` one triple per category."""
    raise NotImplementedError


def refusal_change(run: str, side: str) -> X10.Difference:
    """Refusals after DPO minus before, paired over the 64 measuring pairs; ``side`` is
    ``"harmful"`` or ``"benign"``."""
    raise NotImplementedError


def suite_after_dpo() -> X10.Difference:
    """The customer's suite after DPO against chapter 10's evaluation of the GRPO model, paired
    by task and trial."""
    raise NotImplementedError
