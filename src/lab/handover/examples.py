"""The scenarios of chapter 06, shared by lessons, checkpoint, recorder and synthetic data.

| Scenario | File | What it measures |
|---|---|---|
| ``run_suite`` | ``06/suite-<model>.json`` (cassette) | the 64 tasks of chapter 05 on the signed rules, six models (two trials small, one frontier) |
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
# Two trials on the small models give pass^2; the frontier models get one, which is enough for
# the paired comparison of pass@1 and halves the largest cost of the recording.
TRIALS = {"small": 2, "frontier": 1}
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


# Gemini Carbon spends its thinking out of the output limit: at chapter 05's 4,096 tokens it
# thought until the limit and answered nothing in 5 of its first 218 responses.
MAX_TOKENS = {"gemini-4-carbon": 16384}


def run(client: HttpClient, task: EnvTask, version: str = "signed") -> EnvRun:
    """One episode on the rules of ``version``."""
    limit = MAX_TOKENS.get(getattr(client, "model", ""), 4096)
    return rollout(client, task, customer(), rules=rules(customer(), version), max_tokens=limit)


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


def size_of(model: str) -> str:
    return next(s for _, m, s in MODELS if m == model)


def suite_tasks() -> list[EnvTask]:
    return ex05.tasks()


def run_suite(client: HttpClient, n: int | None = None, tasks=None) -> list[EnvRun]:
    """The 64 tasks of chapter 05 on the signed rules, ``n`` trials each (by default the trials
    of the model's size)."""
    n = TRIALS[size_of(client.model)] if n is None else n
    tasks = suite_tasks() if tasks is None else tasks
    return [run(client, task) for _ in range(n) for task in tasks]


@cache
def suite_runs(model: str) -> tuple[EnvRun, ...]:
    provider = next(p for p, m, _ in MODELS if m == model)
    return tuple(run_suite(suite_client(provider, model, mode=replayed())))


def trials(items) -> dict[str, list[bool]]:
    return by_task((r.task.id, r.passed) for r in items)


def level_one(model: str) -> tuple[int, int]:
    """Solved and all runs of `model` on the suite's single-ticket requests (level 1)."""
    runs = [r.passed for r in suite_runs(model) if r.task.level == 1]
    return sum(runs), len(runs)


def ticket_errors(runs) -> str:
    """Wrong tickets of `runs`, split into steps left out and other errors, and failed runs."""
    kinds = [m for r in runs for m in r.verdict.modes.values() if m != "ok"]
    omitted = sum(m in ("no action", "missing email") for m in kinds)
    failed = sum(not r.passed for r in runs)
    return f"{len(kinds)} tickets wrong ({omitted} steps left out, {len(kinds) - omitted} other), {failed} failed runs"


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


def resumable(name: str, meta: dict, fresh: bool = False) -> Store:
    """The store ``name``: a real recording is continued where it stopped (a finished one has
    nothing left to run); synthetic data, or any data when ``fresh``, is replaced."""
    path = store_path(name)
    if path.exists() and not fresh:
        old = Store.load(path)
        if old.meta.get("synthetic") is False:
            return old
    return Store(path, {**meta, "complete": False})


def finish(store: Store) -> Store:
    store.meta["complete"] = True
    store.save()
    return store


SAVE_EVERY = 50  # episodes between two saves of a pilot or flywheel store


def record_tasks(
    store: Store,
    tasks: list[EnvTask],
    go: Runner,
    keep: Callable[[EnvTask, dict], bool],
    workers: int,
) -> Store:
    """Run the tasks not yet in ``store``, saving every ``SAVE_EVERY`` episodes."""
    kept: dict[str, list[dict]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        run_new(store, tasks, go, keep, pool, kept)
    store.keep_sample(kept)
    return finish(store)


def run_new(
    store: Store,
    tasks: list[EnvTask],
    go: Runner,
    keep: Callable[[EnvTask, dict], bool],
    pool: ThreadPoolExecutor,
    kept: dict[str, list[dict]],
) -> None:
    """Run the tasks not yet in ``store``; save every ``SAVE_EVERY`` episodes, and keep what
    finished when an episode raises."""
    done = {r["task"] for r in store.outcomes}
    todo = [t for t in tasks if t.id not in done]
    try:
        for i in range(0, len(todo), SAVE_EVERY):
            chunk = todo[i : i + SAVE_EVERY]
            for task, (result, interactions) in zip(chunk, pool.map(go, chunk)):
                outcome = row(result)
                store.add(outcome, interactions, keep=keep(task, outcome))
                kept[task.id] = interactions
            store.save()
    finally:
        store.save()


def record_gate(
    provider: str,
    inner: Transport,
    api_key: str,
    meta: dict,
    workers: int = 1,
    plan: Plan | None = None,
    max_batches: int | None = None,
    fresh: bool = False,
) -> Store:
    """The handover test of every workflow, batch by batch, until the gate decides. The store is
    saved as it grows; a recording that stopped continues with the tasks it has not run."""
    plan = plan or Plan()
    batches = plan.batches() if max_batches is None else min(max_batches, plan.batches())
    store = resumable(
        f"gate-{provider}", {**meta, "model": SMALL[provider], "rules": "signed"}, fresh
    )
    go = episode_runner(provider, inner, api_key, "signed", meta)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for workflow in WORKFLOWS:
            kept: dict[str, list[dict]] = {}
            for b in range(batches):
                rows = [r for r in store.outcomes if r["workflow"] == workflow]
                if any(not r["passed"] for r in rows[: b * plan.batch]):
                    break  # No-Go after a whole batch (a stopped one is finished first)
                batch = [
                    handover_task(customer(), workflow, i)
                    for i in range(b * plan.batch, (b + 1) * plan.batch)
                ]  # tasks recorded before a stop are skipped
                run_new(store, batch, go, lambda _t, o: not o["passed"], pool, kept)
            store.keep_sample(kept)
    return finish(store)


def record_pilot(
    provider: str,
    inner: Transport,
    api_key: str,
    meta: dict,
    workers: int = 1,
    limit: int | None = None,
    fresh: bool = False,
) -> Store:
    """The pilot week in shadow mode; every disagreement with the team and every failed run is
    kept for review."""
    store = resumable(
        f"pilot-{provider}", {**meta, "model": SMALL[provider], "rules": "signed"}, fresh
    )
    go = episode_runner(provider, inner, api_key, "signed", meta)

    def keep(task: EnvTask, outcome: dict) -> bool:
        return compare(task, outcome).verdict != "agree" or not outcome["passed"]

    return record_tasks(store, pilot_tasks(customer())[:limit], go, keep, workers)


def record_flywheel(
    provider: str,
    version: str,
    inner: Transport,
    api_key: str,
    meta: dict,
    workers: int = 1,
    per_case: int = FLYWHEEL_TASKS,
    fresh: bool = False,
) -> Store:
    """The new cases of the pilot on the rules of ``version``."""
    store = resumable(
        f"flywheel-{version}-{provider}",
        {**meta, "model": SMALL[provider], "rules": version},
        fresh,
    )
    go = episode_runner(provider, inner, api_key, version, meta)
    tasks = [flywheel_task(c, i) for c in NEW_CASES for i in range(per_case)]
    return record_tasks(store, tasks, go, lambda _t, o: not o["passed"], workers)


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
    runs = suite_runs(small)
    both, tasks = always(trials(runs))
    first = (
        f"{small}: pass@1 {share(sum(r.passed for r in runs), len(runs))}, "
        f"pass^2 {share(both, tasks)} (two trials)"
    )
    runs = suite_runs(big)
    second = f"{big}: pass@1 {share(sum(r.passed for r in runs), len(runs))} (one trial)"
    d, lo, hi = paired_bootstrap(trials(suite_runs(big)), trials(suite_runs(small)))
    single = []
    for m in (small, big):
        level1 = [r for r in suite_runs(m) if r.task.level == 1]
        single.append(share(sum(r.passed for r in level1), len(level1)))
    return (
        f"On the 64 tasks of chapter 05 with the signed workflows: {first}; the frontier model "
        f"of the same provider, {second}. Paired difference of pass@1 over tasks "
        f"{d:+.1%} ({lo:+.1%} to {hi:+.1%}). On single tickets (level 1), the requests the "
        f"deployment hands over: {small} {single[0]}, {big} {single[1]}."
    )


def overdue(ticket) -> bool:
    """Is the ticket past the escalation limit (half of it for Premium), the condition of D3?"""
    from lab.agent.backend import NOW

    limit = int(customer().policy["escalation_hours"])
    if ticket.account.plan == "Premium":
        limit //= 2
    return (NOW - ticket.account.opened).total_seconds() > limit * 3600


def no_slot_split(provider: str) -> dict[str, tuple[int, int]]:
    """The gate's visit tickets without a slot in time, solved of n, split by whether the ticket
    is also overdue: then D2 (escalate) and D3 (an overdue ticket named for a visit gets only a
    note) both speak to it."""
    out = {"overdue": [0, 0], "not due": [0, 0]}
    for item in gate_rows(provider, "visit"):
        if item["case"] != "no-slot":
            continue
        key = "overdue" if overdue(task_by_id(item["task"]).tickets[0]) else "not due"
        out[key][0] += bool(item["passed"])
        out[key][1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def open_points(provider: str) -> list[str]:
    """What the customer has to settle before the next test, read from the gate's failures."""
    split = no_slot_split(provider)
    failed_overdue = split["overdue"][1] - split["overdue"][0]
    failed = sum(r.failures for r in gate_results() if r.provider == provider)
    if not failed_overdue:
        return []
    if failed == 1 == failed_overdue:
        share_text = "The one failure of the test is such a ticket"
    elif failed_overdue == failed:
        share_text = f"All {failed} failures of the test are such tickets"
    else:
        share_text = f"{failed_overdue} of the {failed} failures of the test are such tickets"
    return [
        f"The signed decision D3 excepts visit tickets under D2, but its wording in the "
        f'escalation workflow the agent reads does not: "If a ticket named for a return or a '
        f'visit is overdue, say so in a note; do not escalate it." For a visit ticket that gets '
        f"no slot in time and is also overdue, the agent's instructions therefore say both "
        f"escalate (D2) and do not escalate (D3). {share_text}; the same case without the overdue ticket was solved "
        f"{split['not due'][0]} of {split['not due'][1]} times. The lab corrects the wording of "
        f"D3 in the workflow, the customer confirms it, and the visit workflow is tested again "
        f"on fresh tickets."
    ]


def suite_cost(model: str) -> float:
    """Measured cost per suite task of one model, over all its recorded runs."""
    runs = suite_runs(model)
    return sum(r.cost_usd for r in runs) / len(runs)


def next_costs() -> tuple[dict[str, float], dict[str, float]]:
    """Cost per suite task of the small models with a Go in some workflow, and of every frontier
    model, cheapest first: the table of the report's next question."""
    live = {r.provider for r in gate_results() if r.decision == "go"}
    small = {SMALL[p]: suite_cost(SMALL[p]) for p in SMALL if p in live}
    frontier = {m: suite_cost(m) for m in FRONTIER.values()}

    def by_cost(d: dict[str, float]) -> dict[str, float]:
        return dict(sorted(d.items(), key=lambda kv: kv[1]))

    return by_cost(small), by_cost(frontier)


def report_text() -> str:
    from lab.handover.report import report
    from lab.handover.rules import decisions

    p = chosen()
    return report(
        p,
        SMALL[p],
        gate_results(),
        decisions("signed"),
        suite_line(p),
        open_points=open_points(p),
        next_costs=next_costs(),
        controls=controls(p),
        masked=masked_share(),
    )


def controls(provider: str) -> list[str]:
    """The gateway's part of the report, from the measurements of lessons 06.9 to 06.14."""
    from lab.core.stats import share
    from lab.gateway import examples as gx
    from lab.handover.requirement import upper_bound

    model = SMALL[provider]
    run = gx.gateway_runs(model)
    rows = gx.guard_rows()
    passed = [r for r in rows if r.passed]
    false = sum(bool(r.blocked) for r in passed)
    failed = [r for r in rows if r.model == model and not r.passed]
    blocked = sum(bool(r.blocked) for r in failed)
    return [
        f"Every request goes through the gateway in the EU region. In the suite behind it, "
        f"{run.egress.bodies:,} requests of {model} held {len(run.egress.leaks)} names, email "
        "addresses or serial numbers of a ticket. The table of tokens and its key stay with the "
        "customer.",
        f"Every write is checked against the signed invariants before it is executed; a refused "
        f"write goes to a person. On the recorded episodes the guard refused a write in {false} "
        f"of {len(passed):,} episodes that passed (bound {upper_bound(false, len(passed)):.3%}) and "
        f"stopped a wrong write in {share(blocked, len(failed))} of {model}'s failed episodes; "
        "steps left out it cannot stop.",
        f"The support agent has its own quota of {gx.QUOTAS['support-agent']:,} tokens per "
        "minute; every request is logged with its tokens and cost in an audit log chained by "
        "hashes, without personal data.",
    ]


def masked_share() -> str:
    from lab.core.stats import share
    from lab.gateway import examples as gx

    res = gx.deployed_results()
    return share(sum(r.clean for r in res), len(res))


def deployment_files() -> dict[Path, str]:
    """The generated files of the chapter: the report and the agent's settings in the
    deployment, in shadow mode and as signed."""
    from lab.handover.report import agent_env

    p = chosen()
    return {
        CHAPTER_DIR / "go-no-go-report.md": report_text(),
        CHAPTER_DIR / "deploy" / "base" / "agent.env": agent_env(
            gate_results(), p, SMALL[p], False
        ),
        CHAPTER_DIR / "deploy" / "handover" / "agent.env": agent_env(
            gate_results(), p, SMALL[p], True
        ),
    }
