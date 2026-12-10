"""The scenarios of chapter 06, shared by lessons, checkpoint, recorder and synthetic data.

| Scenario | File | What it measures |
|---|---|---|
| ``run_suite`` | ``06/suite-<model>.json`` (cassette) | the 64 tasks of chapter 05 on the signed rules, two trials, six models |
| ``record_gate`` | ``06/gate-<provider>.json`` (store) | the handover test per workflow: fresh single tickets until Go or No-Go |
| ``record_pilot`` | ``06/pilot-<provider>.json`` (store) | a week of the customer's tickets in shadow mode |
| ``record_flywheel`` | ``06/flywheel-<version>-<provider>.json`` (store) | the pilot's new cases, before and after the rules that the pilot forced |

The suite compares the three small default models of chapter 01 with the three large frontier
models of the same providers, on the same tasks. The gate, the pilot and the flywheel run the
small models only: showing 99.9 percent takes thousands of runs, and the price of one run
decides what that costs (lesson 06.1). Stores keep one row per episode and the recordings worth
reading (``lab.handover.store``); the customer is ``make_customer(0)``, as in chapters 03 to 05.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

from lab.agent.examples import PROVIDERS
from lab.agent.metrics import by_task
from lab.clients import CLIENTS, make_client
from lab.clients.base import HttpClient, Transport, httpx_transport
from lab.core.config import FIXTURES_DIR, get_settings
from lab.core.cost import DEFAULT_MODELS
from lab.core.mode import Mode, get_mode
from lab.customer import Customer, make_customer
from lab.evals import examples as ex05
from lab.evals.env import EnvRun, EnvTask, rollout
from lab.handover.gate import GateResult, Plan, gate_result
from lab.handover.pilot import compare, compare_all
from lab.handover.rules import rules
from lab.handover.store import Store, audit, record_episode, row
from lab.handover.traffic import (
    NEW_CASES,
    WORKFLOWS,
    handover_task,
    make_case,
    pilot_task,
    pilot_tasks,
)

__all__ = ["PROVIDERS", "WORKFLOWS"]

CUSTOMER_SEED = 0
TRIALS = 2
SMALL = dict(DEFAULT_MODELS)  # provider -> the small default model of chapter 01
FRONTIER = {  # provider -> its large frontier model (prices in lab.core.cost)
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-6.2-astra",
    "gemini": "gemini-4-carbon",
}
MODELS = [(p, SMALL[p], "small") for p in PROVIDERS] + [
    (p, FRONTIER[p], "frontier") for p in PROVIDERS
]
FLYWHEEL_TASKS = 24  # per new case
FLYWHEEL_VERSIONS = ("signed", "v2")
DIR = "06"


@cache
def customer() -> Customer:
    return make_customer(CUSTOMER_SEED)


@cache
def signed() -> dict[str, str]:
    return rules(customer(), "signed")


def run(client: HttpClient, task: EnvTask, version: str = "signed") -> EnvRun:
    """One episode on the rules of ``version``."""
    return rollout(client, task, customer(), rules=rules(customer(), version))


def replayed() -> Mode | None:
    """While a chapter is being recorded, the cached results replay what was just written."""
    return Mode.SAMPLE if get_mode() is Mode.RECORD else None


# --- the suite: six models on the hardened tasks of chapter 05 ----------------------------------


def suite_client(
    provider: str, model: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> HttpClient:
    if transport is not None:  # synthetic cassettes
        return CLIENTS[provider](model, transport)
    return make_client(
        provider, model, cassette=f"{DIR}/suite-{model}.json", mode=mode, digest=True
    )


def run_suite(client: HttpClient, n: int = TRIALS) -> list[EnvRun]:
    """The 64 tasks of chapter 05, ``n`` trials each, on the signed rules."""
    return [run(client, task) for _ in range(n) for task in ex05.tasks()]


@cache
def suite_runs(model: str) -> tuple[EnvRun, ...]:
    provider = next(p for p, m, _ in MODELS if m == model)
    return tuple(run_suite(suite_client(provider, model, mode=replayed())))


def trials(items) -> dict[str, list[bool]]:
    return by_task((r.task.id, r.passed) for r in items)


# --- stores: the gate, the pilot and the flywheel -------------------------------------------------


def store_path(name: str) -> Path:
    return get_settings().fixtures_dir / DIR / f"{name}.json"


def small_client(provider: str, transport: Transport, api_key: str = "") -> HttpClient:
    return CLIENTS[provider](SMALL[provider], transport, api_key=api_key)


@cache
def load(name: str) -> Store:
    return Store.load(store_path(name))


def task_by_id(task_id: str) -> EnvTask:
    """Rebuild a task from its id: the generators are seeded, so the id is enough."""
    if m := re.fullmatch(r"gate-(\w+)-(\d+)", task_id):
        return handover_task(customer(), m[1], int(m[2]))
    if m := re.fullmatch(r"pilot-(\d+)", task_id):
        return pilot_task(customer(), int(m[1]))
    if m := re.fullmatch(r"flywheel-([\w-]+)-(\d+)", task_id):
        return flywheel_task(m[1], int(m[2]))
    raise KeyError(task_id)


def flywheel_task(case: str, index: int) -> EnvTask:
    return make_case(customer(), case, index, prefix="flywheel")


def flywheel_tasks() -> list[EnvTask]:
    return [flywheel_task(c, i) for c in NEW_CASES for i in range(FLYWHEEL_TASKS)]


Runner = Callable[[EnvTask], tuple[EnvRun, list[dict]]]


def episode_runner(
    provider: str, inner: Transport, api_key: str, version: str, meta: dict
) -> Runner:
    def go(task: EnvTask) -> tuple[EnvRun, list[dict]]:
        return record_episode(
            lambda t: small_client(provider, t, api_key),
            lambda c: run(c, task, version),
            inner,
            meta,
        )

    return go


def record_gate(
    provider: str,
    inner: Transport,
    api_key: str,
    meta: dict,
    workers: int = 1,
    plan: Plan | None = None,
) -> Store:
    """The handover test of every workflow, batch by batch, until the gate decides."""
    plan = plan or Plan()
    store = Store(
        store_path(f"gate-{provider}"), {**meta, "model": SMALL[provider], "rules": "signed"}
    )
    go = episode_runner(provider, inner, api_key, "signed", meta)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for workflow in WORKFLOWS:
            kept: dict[str, list[dict]] = {}
            for b in range(plan.batches()):
                batch = [
                    handover_task(customer(), workflow, i)
                    for i in range(b * plan.batch, (b + 1) * plan.batch)
                ]
                for task, (result, interactions) in zip(batch, pool.map(go, batch)):
                    store.add(row(result), interactions, keep=not result.passed)
                    kept[task.id] = interactions
                if any(not r["passed"] for r in store.outcomes if r["workflow"] == workflow):
                    break
            store.keep_sample(kept)
    store.save()
    return store


def record_pilot(
    provider: str, inner: Transport, api_key: str, meta: dict, workers: int = 1
) -> Store:
    """The pilot week in shadow mode; every disagreement with the team and every failed run is
    kept for review."""
    store = Store(
        store_path(f"pilot-{provider}"), {**meta, "model": SMALL[provider], "rules": "signed"}
    )
    go = episode_runner(provider, inner, api_key, "signed", meta)
    tasks = pilot_tasks(customer())
    kept = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for task, (result, interactions) in zip(tasks, pool.map(go, tasks)):
            outcome = row(result)
            disagree = compare(task, outcome).verdict != "agree"
            store.add(outcome, interactions, keep=disagree or not outcome["passed"])
            kept[task.id] = interactions
    store.keep_sample(kept)
    store.save()
    return store


def record_flywheel(
    provider: str, version: str, inner: Transport, api_key: str, meta: dict, workers: int = 1
) -> Store:
    """The new cases of the pilot on the rules of ``version``."""
    name = f"flywheel-{version}-{provider}"
    store = Store(store_path(name), {**meta, "model": SMALL[provider], "rules": version})
    go = episode_runner(provider, inner, api_key, version, meta)
    tasks = flywheel_tasks()
    kept = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for task, (result, interactions) in zip(tasks, pool.map(go, tasks)):
            store.add(row(result), interactions, keep=not result.passed)
            kept[task.id] = interactions
    store.keep_sample(kept)
    store.save()
    return store


def live_inner(provider: str) -> tuple[Transport, str]:
    return httpx_transport(), get_settings().key(provider)


# --- what the lessons read ------------------------------------------------------------------------


def gate_rows(provider: str, workflow: str) -> list[dict[str, Any]]:
    return [r for r in load(f"gate-{provider}").outcomes if r["workflow"] == workflow]


@cache
def gate_results() -> tuple[GateResult, ...]:
    return tuple(gate_result(gate_rows(p, w), w, p) for p in PROVIDERS for w in WORKFLOWS)


def pilot_rows(provider: str) -> list[dict[str, Any]]:
    return load(f"pilot-{provider}").outcomes


@cache
def pilot_week() -> tuple[EnvTask, ...]:
    return tuple(pilot_tasks(customer()))


def comparisons(provider: str):
    return compare_all(pilot_week(), pilot_rows(provider))


def flywheel_rows(version: str, provider: str) -> list[dict[str, Any]]:
    return load(f"flywheel-{version}-{provider}").outcomes


def stores() -> list[str]:
    names = [f"gate-{p}" for p in PROVIDERS] + [f"pilot-{p}" for p in PROVIDERS]
    names += [f"flywheel-{v}-{p}" for v in FLYWHEEL_VERSIONS for p in PROVIDERS]
    return names


def cassettes() -> list[str]:
    return [f"suite-{m}" for _, m, _ in MODELS]


def version_of(name: str) -> str:
    return load(name).meta.get("rules", "signed")


def audit_store(name: str, only=None) -> list[str]:
    provider = name.rsplit("-", 1)[1]
    version = version_of(name)
    store = load(name)
    tasks = {t: task_by_id(t) for t in (only if only is not None else store.episodes)}
    return audit(
        store,
        tasks,
        lambda transport: small_client(provider, transport),
        lambda client, task: run(client, task, version),
        only,
    )


FIXTURES = FIXTURES_DIR / DIR


# --- the report and the deployment ----------------------------------------------------------------

CHAPTER_DIR = FIXTURES_DIR.parents[1] / "act-1-rented-intelligence" / "06-the-first-customer"


def chosen() -> str:
    """The provider whose small model the report is written for: the most workflows with a Go,
    then the lowest cost per run of the test."""

    def key(p: str):
        mine = [r for r in gate_results() if r.provider == p]
        runs = sum(r.runs for r in mine)
        return (-sum(r.decision == "go" for r in mine), sum(r.cost_usd for r in mine) / runs)

    return min(PROVIDERS, key=key)


def suite_line(provider: str) -> str:
    from lab.agent.metrics import always
    from lab.core.stats import share
    from lab.evals.stats import paired_bootstrap

    small, big = SMALL[provider], FRONTIER[provider]
    parts = []
    for model in (small, big):
        runs = suite_runs(model)
        both, tasks = always(trials(runs))
        parts.append(
            f"{model}: pass@1 {share(sum(r.passed for r in runs), len(runs))}, "
            f"pass^2 {share(both, tasks)}"
        )
    d, lo, hi = paired_bootstrap(trials(suite_runs(big)), trials(suite_runs(small)))
    return (
        f"On the 64 tasks of chapter 05 with the signed workflows, two trials each: {parts[0]}; "
        f"the frontier model of the same provider, {parts[1]}. Paired difference over tasks "
        f"{d:+.1%} ({lo:+.1%} to {hi:+.1%})."
    )


def report_text() -> str:
    from lab.handover.report import report
    from lab.handover.rules import decisions

    p = chosen()
    return report(p, SMALL[p], gate_results(), decisions("signed"), suite_line(p))


def deployment_files() -> dict[Path, str]:
    """The generated files of the chapter: the report and the Terraform variables."""
    from lab.handover.report import tfvars

    p = chosen()
    return {
        CHAPTER_DIR / "go-no-go-report.md": report_text(),
        CHAPTER_DIR / "deploy" / "shadow.tfvars.json": tfvars(gate_results(), p, SMALL[p], False),
        CHAPTER_DIR / "deploy" / "handover.tfvars.json": tfvars(gate_results(), p, SMALL[p], True),
    }
