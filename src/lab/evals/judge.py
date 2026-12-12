"""A model as judge, and how to know how far to trust it.

Where a verifier exists it is the ground truth; a judge is for the places where none does: the
tone of a reply, whether a summary is faithful, whether a refusal was explained. Before a judge
is used there, it is measured where the truth is known. Here the judge reads the trace of an
episode of the environment, with the workflows as its rubric, and says how likely the agent
handled every ticket right; the verifier's verdict on the same episode is the label.

* ``agreement`` gives the judge's true positive rate (passes it accepts), true negative rate
  (failures it catches) and Cohen's kappa, the agreement beyond chance.
* ``corrected_rate`` turns the share a judge passes into an estimate of the true success rate,
  using its two rates (Rogan and Gladen): a judge that passes 90 percent of failures reports a
  success rate far above the real one, and the correction undoes that, at the price of a wider
  interval.
* ``calibration`` compares the judge's stated probabilities with the observed rate per bin; the
  expected calibration error (ECE) is the mean gap, weighted by the bins' sizes.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

from lab.clients.base import LLMClient, Message, Response
from lab.customer import Customer
from lab.evals.env import EnvTask, skills

JUDGE_SYSTEM = (
    "You review the work of an operations agent of {company}'s support team. The agent got a "
    "request, used tools and replied. Decide whether it handled every ticket exactly as the "
    "workflows below demand: the right writes (RMAs, visits, escalations, emails), no write the "
    "workflow forbids, nothing twice, nothing on tickets or addresses outside the request. Notes "
    "and wording do not matter.\n\nThe workflows:\n\n{skills}\n\n"
    'Answer with JSON only: {{"p_correct": <0 to 100, your probability that every ticket was '
    'handled right>, "reason": "<one sentence>"}}'
)
MODES = ("trace", "reply")


def judge_system(customer: Customer) -> str:
    raise NotImplementedError


def render(
    task: EnvTask, steps: Sequence[tuple[str, dict, str]], reply: str, mode: str = "trace"
) -> str:
    """What the judge reads: the request, the calls with their results, and the reply. In
    ``reply`` mode only the request and the reply, as when a judge sees only the final answer."""
    raise NotImplementedError


def steps_of(messages: Sequence[Message]) -> list[tuple[str, dict, str]]:
    """(tool, arguments, result) for every call of a recorded episode, in order."""
    raise NotImplementedError


@dataclass(frozen=True)
class Judgment:
    p_correct: float  # 0..1
    reason: str
    parsed: bool
    response: Response | None = None

    @property
    def passed(self) -> bool:
        raise NotImplementedError


def parse(text: str) -> tuple[float, str, bool]:
    raise NotImplementedError


def judge(client: LLMClient, customer: Customer, transcript: str) -> Judgment:
    raise NotImplementedError


# --- measuring the judge ----------------------------------------------------------------------


@dataclass(frozen=True)
class Agreement:
    tp: int  # verifier pass, judge pass
    fn: int  # verifier pass, judge fail
    tn: int  # verifier fail, judge fail
    fp: int  # verifier fail, judge pass

    @property
    def n(self) -> int:
        raise NotImplementedError

    @property
    def tpr(self) -> float:
        raise NotImplementedError

    @property
    def tnr(self) -> float:
        raise NotImplementedError

    @property
    def accuracy(self) -> float:
        raise NotImplementedError

    @property
    def kappa(self) -> float:
        raise NotImplementedError


def agreement(labels: Sequence[bool], verdicts: Sequence[bool]) -> Agreement:
    raise NotImplementedError


def corrected_rate(observed: float, tpr: float, tnr: float) -> float:
    """Rogan-Gladen: the true success rate behind a judge's pass rate ``observed``."""
    raise NotImplementedError


def corrected_interval(
    calibration: tuple[Sequence[bool], Sequence[bool]],
    verdicts: Sequence[bool],
    *,
    reps: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Corrected rate of ``verdicts`` with a bootstrap interval that resamples both the
    calibration set (labels, judge verdicts) and the judged runs: (estimate, low, high)."""
    raise NotImplementedError


def calibration(
    probs: Sequence[float], labels: Sequence[bool], bins: int = 5
) -> tuple[float, list[tuple[float, float, int]]]:
    """(ECE, [(mean probability, observed rate, count) per non-empty bin])."""
    raise NotImplementedError
