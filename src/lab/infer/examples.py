"""The measurements of chapter 14's lessons: the GPU runs ``ie-bench`` in
``data/fixtures/14/gpu`` (``scripts/inference_gpu.py``) and chapter 13's recorded tickets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from math import comb

import numpy as np

from lab.core.config import FIXTURES_DIR

GPU_DIR = FIXTURES_DIR / "14" / "gpu"
TICKET_SECONDS = 10.0  # the agent's objective (lab.serve.examples.OBJECTIVES)


@cache
def gpu(part: str, card: str = "h100", run: str = "") -> dict:
    """One measurement of the recorded ``ie-bench`` runs on ``card`` ("h100" or "l40s"): the
    newest run on that card that holds the part without an error, among the runs whose name ends
    with ``run``."""
    raise NotImplementedError


def steps(fmt: str = "bf16", card: str = "h100") -> dict[tuple[int, int], float]:
    """Seconds between the tokens of a pure decode step, by (batch, context), as the client sees
    them (median)."""
    raise NotImplementedError


def prefills(fmt: str = "bf16", card: str = "h100") -> dict[int, float]:
    """Seconds to the first token of one prompt on an idle engine, by its tokens (median)."""
    raise NotImplementedError


def ticket_times(fmt: str = "bf16", card: str = "h100") -> np.ndarray:
    """Seconds of model time of each recorded ticket, measured on the idle engine."""
    raise NotImplementedError


@cache
def layer_errors() -> dict[str, dict[str, np.ndarray]]:
    """format -> {"weight", "output"}: the relative errors of the rounded layers."""
    raise NotImplementedError


@cache
def ticket_shape() -> tuple[np.ndarray, np.ndarray]:
    """(turns, reply tokens) of the recorded one-ticket episodes."""
    raise NotImplementedError


def ticket_seconds(step: float, first: float) -> np.ndarray:
    """Seconds of model time each recorded ticket takes on an idle GPU (a calculation): every
    turn waits ``first`` seconds for its first token and ``step`` for each one after it."""
    raise NotImplementedError


def step_needed(first: float, quantile: float = 0.99, bound: float = TICKET_SECONDS) -> float:
    """The longest step at which ``quantile`` of the recorded tickets stay within ``bound``."""
    raise NotImplementedError


# --- the evaluations per format (lessons 14.8 and 14.9) --------------------------------------------

FIRST_EVAL = "150048"  # the run that evaluated bf16 before the one with every format


@cache
def episodes(fmt: str = "bf16", run: str = "") -> tuple[dict, ...]:
    """The episodes of one format on chapter 05's 64 tasks, 32 trials each."""
    raise NotImplementedError


def trials(fmt: str = "bf16", run: str = "") -> dict[str, list[bool]]:
    """task -> its outcomes, the shape ``lab.evals.stats`` compares."""
    raise NotImplementedError


def pass_k(outcomes: dict[str, list[bool]], k: int) -> dict[str, list[float]]:
    """pass^k per task: the chance that ``k`` of its recorded trials, drawn without replacement,
    all passed. A list of one number per task, so that ``paired_bootstrap`` can compare it."""
    raise NotImplementedError


@cache
def judged(fmt: str = "bf16", run: str = "") -> tuple[list, np.ndarray, list[str], list]:
    """(router's features, verifier's outcomes, task ids, judge's features) per episode, what
    chapter 11's decision models read."""
    raise NotImplementedError


# --- speculative decoding (lessons 14.11 and 14.12) ------------------------------------------------


@dataclass(frozen=True)
class DraftRow:
    """One draft at one number of requests in flight."""

    tokens_per_second: float  # over the whole run, prompts included
    step: float  # seconds of a step that only decodes, mean
    decode_share: float  # share of the run's time spent in such steps
    accepted: tuple[int, ...]  # guesses accepted per position
    drafts: int  # steps of a sequence that carried a guess
    steps: int
    tokens: int

    @property
    def per_step(self) -> float:
        """Tokens a sequence gets from one step."""
        raise NotImplementedError


def drafts(name: str, temperature: float = 0.7) -> dict[int, DraftRow]:
    """requests in flight -> what draft ``name`` (``lab.infer.gpu.DRAFTS``) did."""
    raise NotImplementedError


# --- the engine under load, and the simulator (lessons 14.13 to 14.16) ------------------------------


@cache
def served(part: str, card: str = "h100") -> tuple:
    """Every request of a load or chunk part, as ``lab.serve.slo.check`` reads them."""
    raise NotImplementedError


@cache
def reports(part: str, card: str = "h100") -> dict:
    """class -> its report against the customer's objectives (lesson 13.2) in a measured run."""
    raise NotImplementedError


@cache
def steptime(fmt: str = "bf16", card: str = "h100"):
    """The engine's step-time model, fitted on the measured grid of one format on one card."""
    raise NotImplementedError


@cache
def simulations() -> dict:
    """The recorded simulations (``scripts/simulate_chapter14.py``)."""
    raise NotImplementedError


def step_columns(part: str, card: str = "h100") -> dict[str, np.ndarray]:
    """The steps the engine took in a load or chunk part, as arrays; the last ones, which it did
    not report the time of, are left out."""
    raise NotImplementedError


def compare(card: str, scale: int) -> dict[str, tuple[float, float]]:
    """One measured load and the simulator's run of the same requests: name -> (engine,
    simulator). Latencies in milliseconds are the installer batches', the largest class."""
    raise NotImplementedError
