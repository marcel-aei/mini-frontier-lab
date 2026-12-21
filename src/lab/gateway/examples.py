"""The scenarios of lessons 06.9 to 06.14, shared by lessons, checkpoint, recorder and synthetic data.

| Scenario | File | What it measures |
|---|---|---|
| ``gateway_runs`` | ``06/gateway-suite-<model>.json`` (cassette) | the suite of lesson 06.3 on the small models, through the gateway |
| ``batch_results`` | none (generated) | the detector on the installer batches, against their ground truth |
| ``guard_rows`` | the stores and suite cassettes of chapter 06 | the write guard on every recorded episode |
| ``demand`` | none (calculation) | an assumed day of traffic of four tenants, sized from the recorded episodes |

The customer is ``make_customer(0)``, as everywhere in chapter 06.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from functools import cache
from typing import Any

from lab.clients.base import HttpClient, HttpRequest, Transport
from lab.core.mode import Mode
from lab.evals.env import EnvRun, EnvTask
from lab.gateway import ner
from lab.gateway.batches import TYPES, Batch, BatchResult, check, make_batch, name_form
from lab.gateway.gateway import ENV_FIELDS, Gateway
from lab.gateway.guard import check_writes
from lab.gateway.pii import RULES, Detector, Vault
from lab.gateway.quota import Tenant
from lab.handover import examples as ex

PROVIDERS = ex.PROVIDERS
SMALL = ex.SMALL
DIR = ex.DIR
KEY = b"tenant key of the support agent; a real gateway keeps it in a secret manager"
SUPPORT = Tenant("support-agent", 0, fields=ENV_FIELDS)
RULE_SETS = {
    "patterns": ("patterns",),
    "+ names": ("patterns", "names"),
    "+ repeats": RULES,
}
BATCHES = 3000  # a little more than the 2,995 clean batches that would show 99.9 percent


# --- the suite through the gateway -----------------------------------------------------------


class Egress:
    """A transport in front of another that reads every request body before it leaves, and
    counts the values of personal data in it (``truth``)."""

    def __init__(self, inner: Transport, truth: set[str]) -> None:
        raise NotImplementedError("__init__")

    def __call__(self, req: HttpRequest):
        raise NotImplementedError("__call__")


def truth(tasks: list[EnvTask]) -> set[str]:
    """Every value of personal data the tasks' tickets hold: names, email addresses, serials."""
    raise NotImplementedError("truth")


@dataclass
class GatewayRun:
    runs: list[EnvRun]
    gateway: Gateway
    egress: Egress


def gateway_client(
    provider: str, model: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> tuple[Gateway, Egress]:
    raise NotImplementedError("gateway_client")


def run_gateway_suite(gateway: Gateway, tasks: list[EnvTask] | None = None) -> list[EnvRun]:
    """The suite of lesson 06.3, two trials, on the signed rules, every request through
    ``gateway``."""
    raise NotImplementedError("run_gateway_suite")


@cache
def gateway_runs(model: str) -> GatewayRun:
    raise NotImplementedError("gateway_runs")


def paired(model: str) -> tuple[list[bool], list[bool]]:
    """Per suite run, solved without and with the gateway, in the same order."""
    raise NotImplementedError("paired")


# --- the installer batches ---------------------------------------------------------------------


@cache
def batches(n: int = BATCHES, tickets: int = 6) -> tuple[Batch, ...]:
    """The installer batches of lesson 08.8, with seeds from 0: the same text in both lessons."""
    raise NotImplementedError("batches")


@cache
def batch_results(rule_set: str, n: int = BATCHES, tickets: int = 6) -> tuple[BatchResult, ...]:
    """Each batch against what the detector with ``rule_set`` finds in it."""
    raise NotImplementedError("batch_results")


def recall_by_kind(results) -> dict[str, tuple[int, int]]:
    """(pieces caught, pieces) per kind of personal data."""
    raise NotImplementedError("recall_by_kind")


def pieces_per_batch(n: int = BATCHES) -> float:
    """The mean number of pieces of personal data in a batch, the m of the clean-batch formula."""
    raise NotImplementedError("pieces_per_batch")


# --- the named-entity model (lesson 06.13) ------------------------------------------------------

DETECTORS = ("rules", "model", "rules + model")
ERROR_CODE = re.compile(r"\bE-\d+\b")


def detector_spans(name: str, i: int, text: str, threshold: float = ner.THRESHOLD) -> list:
    """The spans of one detector in batch ``i``: the rules of lesson 06.12, the recorded model, or
    both, with ``repeat`` over every name either found."""
    raise NotImplementedError("detector_spans")


@cache
def ner_results(name: str, threshold: float = ner.THRESHOLD) -> tuple[BatchResult, ...]:
    raise NotImplementedError("ner_results")


DEPLOYED = (0.3, tuple(k for k in ner.KIND_OF.values() if k != "SERIAL"))  # exercise 06.14


@cache
def deployed_results() -> tuple[BatchResult, ...]:
    """Rules and model at the setting the exercise of lesson 06.14 chooses: threshold 0.3, the
    model's serial numbers ignored (the pattern catches them and the model mistakes error codes
    for them)."""
    raise NotImplementedError("deployed_results")


def codes_lost(name: str, threshold: float = ner.THRESHOLD) -> tuple[int, int]:
    """Error codes ("E-975") a detector replaces, out of all: what the agent needs and loses."""
    raise NotImplementedError("codes_lost")


def names_by_form(results) -> dict[str, tuple[int, int]]:
    """Names caught out of present, by how the request writes them."""
    raise NotImplementedError("names_by_form")


# --- the write guard on the recorded episodes --------------------------------------------------


@dataclass(frozen=True)
class GuardRow:
    source: str  # gate | pilot | suite
    model: str
    passed: bool
    blocked: tuple[str, ...]  # reasons of the writes the guard refused
    modes: tuple[str, ...]  # failure modes of the wrong tickets


@cache
def guard_rows() -> tuple[GuardRow, ...]:
    raise NotImplementedError("guard_rows")


# --- a day of traffic, for the quotas ----------------------------------------------------------

MINUTES = 24 * 60
CAPACITY = 400_000  # tokens per minute for the account (assumed provider tier)
TENANTS = {  # name -> (requests per working hour, tokens per request): assumed, see ``demand``
    "chat-app": (900, 6_000),
    "search": (600, 2_500),
    "support-agent": (120, 0),  # 0: tokens per request from the recorded gate episodes
    "partner-batches": (0, 9_000),  # arrives in bursts, see ``demand``
}
QUOTAS = {
    "chat-app": 150_000,
    "search": 50_000,
    "support-agent": 60_000,
    "partner-batches": 120_000,
}


@cache
def request_tokens() -> float:
    """Mean prompt tokens per request of the support agent on the recorded gate episodes."""
    raise NotImplementedError("request_tokens")


def demand(runaway: bool = True, seed: int = 0) -> dict[str, list[float]]:
    """Tokens per minute of each tenant over one day (a calculation on assumed traffic).

    Working hours 8 to 18 carry the chat app, the search and the support agent at their hourly
    rates with random variation. The installer batches arrive as imports at 9:00 and 14:00, each
    sending 1,500 requests within ten minutes. With ``runaway`` an integration test of the chat app
    retries a failing request in a loop from 11:00 to 12:00, 150 requests a minute.
    """
    raise NotImplementedError("demand")


def costs_per_request() -> dict[str, dict[str, Any]]:
    """Per small model: requests, tokens and cost of the suite through the gateway, from its
    audit log."""
    raise NotImplementedError("costs_per_request")
