"""The customer's load on its own model: three classes of request, over a working day.

The requests themselves are recorded (``scripts/record_chapter13.py``): the conversations of
chapters 03 and 05 rendered with the chat template and tokenizer of the customer's model, so
that every prompt has its real length and two requests share exactly the tokens they would
share. How many of them arrive, and when, is an assumption of the generator, stated here:

* ``chat``: the staff's questions to the chat app with search (chapter 03). ``STAFF`` people ask
  ``QUESTIONS_PER_PERSON`` questions on a working day; one request each.
* ``agent``: the support tickets of chapter 06, ``TICKETS_PER_DAY`` a working day, one ticket
  each (chapter 05's level 1). The router of chapter 11 sends a share ``OWN_SHARE`` of them to
  the customer's model; the rest go to the API and are no load here. A ticket is a chain of
  turns: each turn's request arrives ``TOOL_SECONDS`` after the previous turn's last token.
* ``batch``: the installer batches of chapter 06, ``BATCHES_PER_MONTH`` a month over
  ``WORKING_DAYS`` days, three to ten tickets each (levels 2 to 4), all on the customer's model
  because their data may not leave its systems. Their target is a deadline: done by 07:00 the
  next morning.

Arrivals are a Poisson process whose rate follows the hours of a working day (``PROFILE``): a
morning peak, a dip at lunch, a smaller afternoon peak. ``day`` draws one day; ``scale`` stands
for a customer that many times as large, or that many customers on one GPU.

A drawn conversation is used many times. So that two draws do not share more than two real
requests would, every token after the prompt that all conversations of a class share (the
system prompt and tool definitions) is shifted by a number drawn per draw: the draw keeps its
own internal structure (each turn extends the one before) and shares only the common prefix
with the others.
"""

from __future__ import annotations

import base64
import json
import random
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from lab.serve.scheduler import Request

FIXTURES = Path(__file__).resolve().parents[3] / "data" / "fixtures" / "13"
VOCAB = 248_320  # Qwen3.5's vocabulary (lab.hardware.roofline.qwen35_2b)

STAFF = 150  # assumed: staff who use the chat app
QUESTIONS_PER_PERSON = 6  # assumed, per working day
TICKETS_PER_DAY = 100  # chapter 06: lab.handover.report.TICKETS_PER_MONTH over 22 days
OWN_SHARE = 0.5  # assumed share of tickets the router sends to the own model (chapter 11)
BATCHES_PER_MONTH = 30_000  # chapter 06: lab.handover.report.NEXT_REQUESTS_PER_MONTH
WORKING_DAYS = 22
TOOL_SECONDS = 0.5  # assumed: a tool call of the agent, from reply to next request
DAY_START, DAY_END = 8, 18  # the working day, hours
DEADLINE_HOUR = 31  # a batch is due at 07:00 the next morning (24 + 7)
# relative arrival rate in each hour from DAY_START (assumed shape, mean 1)
PROFILE = (0.6, 1.4, 1.6, 1.3, 0.6, 0.8, 1.2, 1.2, 0.8, 0.5)
CLASSES = ("chat", "agent", "batch")
PRIORITY = {"chat": 0, "agent": 1, "batch": 2}


@dataclass(frozen=True)
class Conversation:
    id: str
    cls: str
    tokens: np.ndarray
    turns: tuple[tuple[int, int], ...]  # (prompt tokens, reply tokens) per request
    level: int = 0


@cache
def recorded() -> dict[str, tuple[Conversation, ...]]:
    """The recorded conversations by class (``chat``, ``agent``: level 1, ``batch``: 2 to 4)."""
    raise NotImplementedError


def shared_prefix(convs) -> int:
    """Tokens that every conversation of the list starts with."""
    raise NotImplementedError


def requests_of(conv: Conversation, name: str, arrival: float, salt: int, shared: int,
                priority: int = 0, deadline: float | None = None) -> list[Request]:  # fmt: skip
    """The requests of one draw of ``conv``: one per turn, each after the one before."""
    raise NotImplementedError


def per_day() -> dict[str, float]:
    """Tasks of each class on one working day (a calculation from the assumptions above)."""
    raise NotImplementedError


def rate(hour: float) -> float:
    """Relative arrival rate at ``hour`` of the day (0 outside the working day)."""
    raise NotImplementedError


def day(seed: int = 0, scale: float = 1.0, hours: tuple[float, float] = (DAY_START, DAY_END),
        classes=CLASSES, counts: dict[str, float] | None = None) -> list[Request]:  # fmt: skip
    """The requests of one working day between ``hours`` (clock in seconds from midnight),
    ``scale`` times the customer's load. Tasks of a class arrive as a Poisson process with rate
    ``per_day * PROFILE / 10 h``; ``counts`` replaces ``per_day()`` for some classes."""
    raise NotImplementedError


def tokens(requests) -> dict[str, dict[str, int]]:
    """Prompt and reply tokens of a list of requests, by class."""
    raise NotImplementedError
