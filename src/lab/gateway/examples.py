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
        self.inner, self.bodies, self.leaks = inner, 0, []
        self.truth = sorted(truth, key=len, reverse=True)

    def __call__(self, req: HttpRequest):
        self.bodies += 1
        text = json.dumps(req.body, ensure_ascii=False)
        lower = text.lower()
        found = [v for v in self.truth if v.lower() in lower]  # fast filter, then whole words
        if found:
            pattern = r"(?<![\w.@-])(" + "|".join(re.escape(v) for v in found) + r")(?![\w@-])"
            self.leaks += re.findall(pattern, text, re.IGNORECASE)
        return self.inner(req)


def truth(tasks: list[EnvTask]) -> set[str]:
    """Every value of personal data the tasks' tickets hold: names, email addresses, serials."""
    out: set[str] = set()
    for t in tasks:
        for tk in t.tickets:
            out |= {tk.account.name, tk.email, tk.account.serial}
    return out


@dataclass
class GatewayRun:
    runs: list[EnvRun]
    gateway: Gateway
    egress: Egress


def gateway_client(
    provider: str, model: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> tuple[Gateway, Egress]:
    if transport is not None:  # synthetic cassettes
        from lab.clients import CLIENTS

        inner: HttpClient = CLIENTS[provider](model, transport)
    else:
        from lab.clients import make_client

        inner = make_client(
            provider, model, cassette=f"{DIR}/gateway-suite-{model}.json", mode=mode, digest=True
        )
    egress = Egress(inner.transport, truth(ex.suite_tasks()))
    inner.transport = egress
    return Gateway(inner, SUPPORT, Vault(KEY)), egress


def run_gateway_suite(gateway: Gateway, tasks: list[EnvTask] | None = None) -> list[EnvRun]:
    """The suite of lesson 06.3, two trials, on the signed rules, every request through
    ``gateway``."""
    tasks = ex.suite_tasks() if tasks is None else tasks
    return [ex.run(gateway, task) for _ in range(ex.TRIALS["small"]) for task in tasks]


@cache
def gateway_runs(model: str) -> GatewayRun:
    provider = next(p for p, m in SMALL.items() if m == model)
    gateway, egress = gateway_client(provider, model, mode=ex.replayed())
    return GatewayRun(run_gateway_suite(gateway), gateway, egress)


def paired(model: str) -> tuple[list[bool], list[bool]]:
    """Per suite run, solved without and with the gateway, in the same order."""
    plain = [r.passed for r in ex.suite_runs(model)]
    masked = [r.passed for r in gateway_runs(model).runs]
    return plain, masked


# --- the installer batches ---------------------------------------------------------------------


@cache
def batches(n: int = BATCHES, tickets: int = 6) -> tuple[Batch, ...]:
    """The installer batches of lesson 08.5, with seeds from 0: the same text in both lessons."""
    return tuple(make_batch(s, tickets=tickets) for s in range(n))


@cache
def batch_results(rule_set: str, n: int = BATCHES, tickets: int = 6) -> tuple[BatchResult, ...]:
    """Each batch against what the detector with ``rule_set`` finds in it."""
    detector = Detector(RULE_SETS[rule_set])
    return tuple(check(b, detector.find(b.text)) for b in batches(n, tickets))


def recall_by_kind(results) -> dict[str, tuple[int, int]]:
    """(pieces caught, pieces) per kind of personal data."""
    out = {k: [0, 0] for k in TYPES}
    for r in results:
        missed = set(r.missed)
        for s in r.batch.spans:
            out[s.kind][0] += s not in missed
            out[s.kind][1] += 1
    return {k: (a, b) for k, (a, b) in out.items()}


def pieces_per_batch(n: int = BATCHES) -> float:
    """The mean number of pieces of personal data in a batch, the m of the clean-batch formula."""
    return sum(len(b.spans) for b in batches(n)) / n


# --- the named-entity model (lesson 06.13) ------------------------------------------------------

DETECTORS = ("rules", "model", "rules + model")
ERROR_CODE = re.compile(r"\bE-\d+\b")


def detector_spans(name: str, i: int, text: str, threshold: float = ner.THRESHOLD) -> list:
    """The spans of one detector in batch ``i``: the rules of lesson 06.12, the recorded model, or
    both, with ``repeat`` over every name either found."""
    if name == "rules":
        return Detector(RULES).find(text)
    rules = RULES if name == "rules + model" else ("repeat",)
    return Detector(rules).find(text, ner.spans(i, threshold))


@cache
def ner_results(name: str, threshold: float = ner.THRESHOLD) -> tuple[BatchResult, ...]:
    return tuple(
        check(b, detector_spans(name, i, b.text, threshold)) for i, b in enumerate(batches())
    )


DEPLOYED = (0.3, tuple(k for k in ner.KIND_OF.values() if k != "SERIAL"))  # exercise 06.14


@cache
def deployed_results() -> tuple[BatchResult, ...]:
    """Rules and model at the setting the exercise of lesson 06.14 chooses: threshold 0.3, the
    model's serial numbers ignored (the pattern catches them and the model mistakes error codes
    for them)."""
    t, kinds = DEPLOYED
    return tuple(
        check(b, Detector(RULES).find(b.text, ner.spans(i, t, kinds)))
        for i, b in enumerate(batches())
    )


def codes_lost(name: str, threshold: float = ner.THRESHOLD) -> tuple[int, int]:
    """Error codes ("E-975") a detector replaces, out of all: what the agent needs and loses."""
    lost = total = 0
    for i, b in enumerate(batches()):
        spans = detector_spans(name, i, b.text, threshold)
        for m in ERROR_CODE.finditer(b.text):
            total += 1
            lost += any(s.start < m.end() and m.start() < s.end for s in spans)
    return lost, total


def names_by_form(results) -> dict[str, tuple[int, int]]:
    """Names caught out of present, by how the request writes them."""
    out: dict[str, list[int]] = {}
    for r in results:
        missed = set(r.missed)
        for s in r.batch.spans:
            if s.kind == "name":
                row = out.setdefault(name_form(r.batch, s), [0, 0])
                row[0] += s not in missed
                row[1] += 1
    return {k: (a, b) for k, (a, b) in sorted(out.items())}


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
    c = ex.customer()
    out = []
    for p in PROVIDERS:
        for name in ("gate", "pilot"):
            for r in ex.load(f"{name}-{p}").outcomes:
                task = ex.task_by_id(r["task"])
                b = check_writes(task, c, [tuple(w) for w in r["writes"]])
                modes = () if r["passed"] else (r["mode"],)
                out.append(GuardRow(name, SMALL[p], r["passed"], tuple(x.reason for x in b), modes))
        for run in ex.suite_runs(SMALL[p]):
            b = check_writes(run.task, c, list(run.writes))
            modes = tuple(m for m in run.verdict.modes.values() if m != "ok")
            out.append(GuardRow("suite", SMALL[p], run.passed, tuple(x.reason for x in b), modes))
    return tuple(out)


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
    rows = [r for p in PROVIDERS for r in ex.load(f"gate-{p}").outcomes]
    return sum(r["prompt_tokens"] for r in rows) / sum(r["steps"] for r in rows)


def demand(runaway: bool = True, seed: int = 0) -> dict[str, list[float]]:
    """Tokens per minute of each tenant over one day (a calculation on assumed traffic).

    Working hours 8 to 18 carry the chat app, the search and the support agent at their hourly
    rates with random variation. The installer batches arrive as imports at 9:00 and 14:00, each
    sending 1,500 requests within ten minutes. With ``runaway`` an integration test of the chat app
    retries a failing request in a loop from 11:00 to 12:00, 150 requests a minute.
    """
    rng = random.Random(seed)
    out = {t: [0.0] * MINUTES for t in TENANTS}
    per_request = {t: size or request_tokens() for t, (_, size) in TENANTS.items()}
    for m in range(MINUTES):
        hour = m // 60
        for t, (per_hour, _) in TENANTS.items():
            if per_hour and 8 <= hour < 18:
                n = max(0.0, rng.gauss(per_hour / 60, (per_hour / 60) ** 0.5))
                out[t][m] += n * per_request[t]
        if m in range(9 * 60, 9 * 60 + 10) or m in range(14 * 60, 14 * 60 + 10):
            out["partner-batches"][m] += 150 * per_request["partner-batches"]
        if runaway and 11 * 60 <= m < 12 * 60:
            out["chat-app"][m] += 150 * per_request["chat-app"]
    return out


def costs_per_request() -> dict[str, dict[str, Any]]:
    """Per small model: requests, tokens and cost of the suite through the gateway, from its
    audit log."""
    return {m: gateway_runs(m).gateway.audit.totals("model")[m] for m in SMALL.values()}
