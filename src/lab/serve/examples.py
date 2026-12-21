"""The measurements of chapter 13's lessons, from the recordings in ``data/fixtures/13``: the
customer's requests rendered with its model's tokenizer (``prompts.json``) and the GPU run
``sv-bench`` (``scripts/serving_gpu.py``, started by the workflow *Train on GPU*)."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from lab.serve.engine import StepShape, Trace
from lab.serve.slo import Objective
from lab.serve.steptime import StepTime, fit

FIXTURES = Path(__file__).resolve().parents[3] / "data" / "fixtures"
GPU_DIR = FIXTURES / "13" / "gpu"
BENCH = "sv-bench"  # the recorded run, set when it is collected

# The customer's objectives (lesson 13.2): staff reading a streamed answer, an agent's ticket
# that a person checks, and a batch due the next morning.
OBJECTIVES = {
    "chat": Objective(ttft=1.0, tpot=0.05),
    "agent": Objective(task=10.0),
    "batch": Objective(deadline=True),
}


def _runs() -> list[Path]:
    raise NotImplementedError


@cache
def gpu(part: str, run: str = "") -> dict:
    """One measurement of the recorded ``sv-bench`` runs: the newest run that holds the part
    without an error (a later run may repeat only the parts an earlier one could not finish),
    or the part of the run whose name ends with ``run``, for the engine's earlier versions."""
    raise NotImplementedError


def _shape(row: dict) -> StepShape:
    """A grid step's shape; its decoders all have the same length, so the padded gather reads
    exactly their context (recorded before ``decode_padded`` existed)."""
    raise NotImplementedError


@cache
def engine_steps(run: str = "") -> list[tuple[StepShape, float, dict]]:
    """(shape, seconds, case) of every measured step of the engine."""
    raise NotImplementedError


@cache
def engine_steptime(run: str = "") -> StepTime:
    """The step-time model of the engine, fitted on all of its measured steps."""
    raise NotImplementedError


def qwen_shape(row: dict) -> StepShape:
    """The shape of a measured step of the customer's model (one prefill or one decode)."""
    raise NotImplementedError


@cache
def qwen_steps() -> list[tuple[StepShape, float, dict]]:
    raise NotImplementedError


@cache
def qwen_steptime() -> StepTime:
    """The step-time model of the customer's model on the H100, fitted on its prefills and
    decodes (Hugging Face's implementation, one kind of work per step)."""
    raise NotImplementedError


@cache
def replayed(name: str) -> Trace:
    """The engine's run of one load, scheduled again with its measured step times
    (``lab.serve.sim.replay``): the same steps, now with every step's padded gather."""
    raise NotImplementedError


FIT_LOADS = ("x1", "x8-static", "x32")  # the loads the running engine's model is fitted on


@cache
def running_steptime(loads: tuple[str, ...] = FIT_LOADS) -> StepTime:
    """The step-time model of the engine fitted on the steps it took while serving ``loads``
    (lesson 13.13), with the shapes it recorded; the other loads stay for testing it."""
    raise NotImplementedError


@cache
def load(name: str, run: str = "") -> tuple[dict, Trace]:
    """One load the engine served: its settings and its trace (``run`` as in ``gpu``)."""
    raise NotImplementedError


# --- what the API delivers today (lesson 13.2) ----------------------------------------------------


@cache
def api_chat_seconds() -> dict[str, list[float]]:
    """Seconds from request to complete answer of chapter 03's chat questions with search, per
    provider (recorded with the requests, not streamed)."""
    raise NotImplementedError


@cache
def api_ticket_seconds() -> dict[str, list[float]]:
    """Seconds the frontier model took over all turns of a one-ticket episode of chapter 05,
    per provider (the model's time only; the tools answered at once)."""
    raise NotImplementedError


@cache
def api_streams() -> dict[str, dict]:
    """Time to the first token and per token of chapter 02's one streamed answer per provider."""
    raise NotImplementedError


# --- the recorded simulations (scripts/simulate_chapter13.py) ------------------------------------


@cache
def simulations() -> dict:
    """The simulator's runs of the peak hour, with the step-time models fitted on the GPU run."""
    raise NotImplementedError


def run_summary(name: str) -> dict:
    """The summary of one recorded run (``lab.serve.sim.summary``)."""
    raise NotImplementedError


@cache
def run_done(name: str) -> tuple:
    """Every request a recorded run served (only the runs the lessons follow request by request)."""
    raise NotImplementedError
