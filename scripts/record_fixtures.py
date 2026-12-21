"""Re-records the cassettes of a chapter with real API calls.

Needs ANTHROPIC_API_KEY, OPENAI_API_KEY and GEMINI_API_KEY, from ``.env`` locally or from the
repository secrets in the workflow "Record fixtures". Cost for chapter 01: under 5 cents, for
chapter 02 (about 1.9 million tokens on the three small default models): under one dollar,
chapter 03 (about 1,200 requests, 1.1 million tokens): under one dollar, chapter 04 (about 5,000
requests, about 15 million tokens, most of them in the design with every document in the
prompt): under 5 dollars, chapter 05 (about 7,000 requests, the environment first, then the
judges of its episodes): under 5 dollars, chapter 10 (the teachers on requests of other
customers, 384 episodes): under 3 dollars, chapter 06 (the suite on three small and three
frontier models, then the handover test, the pilot and the flywheel on the small models; about
25 to 60 dollars, with a smoke run and a budget limit first): see ``record_chapter06``.
Afterwards run ``make test``: the checkpoint checks whether the real responses still meet the
goal (real models phrase things differently than the synthetic cassettes).

Cassettes store the URL, the request body and the response, never headers, so no API key ends
up in them. ``scripts/scan_secrets.py`` checks that after every recording.

Usage: ``make record CHAPTER=01`` or
``uv run python scripts/record_fixtures.py --chapter 01 [provider ...]``
"""

from __future__ import annotations

import argparse
import csv
import sys

from lab.clients import Message, make_client, run_tool_loop
from lab.clients.examples import LAB_HANDBOOK, PROMPTS, PROVIDERS, TOOLS, chapter01_client
from lab.core.config import FIXTURES_DIR
from lab.core.mode import Mode


def record_chapter01(providers: list[str]) -> None:
    for provider in providers:
        for scenario in ("hello", "tool-loop", "tool-error"):
            client = chapter01_client(provider, scenario, mode=Mode.RECORD)
            msgs = [Message.user(PROMPTS[scenario])]
            if scenario == "hello":
                client.complete(msgs, system=LAB_HANDBOOK)
            else:
                run_tool_loop(client, msgs, TOOLS, system=LAB_HANDBOOK)
            print(f"recorded: 01/{scenario}-{provider}.json")
    if "anthropic" in providers:
        for effort in ("low", "medium", "high"):
            client = make_client(
                "anthropic",
                cassette=f"01/effort-{effort}-anthropic.json",
                mode=Mode.RECORD,
                effort=effort,
            )
            client.complete([Message.user("How many primes are there below 100?")])
            print(f"recorded: 01/effort-{effort}-anthropic.json")

    sys.path.insert(0, str(FIXTURES_DIR.parents[1] / "scripts"))
    from make_synthetic_fixtures import billing_rows

    rows = billing_rows()
    with (FIXTURES_DIR / "01" / "billing.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cassette", "request", "model", "usd"])
        w.writeheader()
        w.writerows(rows)
    print(f"billing.csv recomputed ({len(rows)} rows)")


def record_chapter02(providers: list[str]) -> None:
    from lab.chat import examples as ex
    from lab.chat.context import STRATEGIES

    def client(provider: str, cassette: str):
        print(f"recording: 02/{cassette}.json", flush=True)
        return ex.chat_client(provider, cassette, mode=Mode.RECORD)

    if "anthropic" in providers:
        ex.run_tree(client("anthropic", "tree-anthropic"))
    for p in providers:
        for position in ("tail", "head"):
            ex.run_layout(client(p, f"layout-{position}-{p}"), position)
        ex.run_rot(client(p, f"rot-{p}"))
        for strategy in STRATEGIES:
            ex.run_recall(client(p, f"recall-{strategy}-{p}"), strategy)
        ex.run_stream(client(p, f"stream-{p}"))


def record_chapter03(providers: list[str], only: str = "") -> None:
    """Contexts and reranking with Anthropic, embeddings with OpenAI and Gemini, answers with
    all three. Order matters: the embeddings of the contextual chunks need the contexts. With
    ``only="synthetic"`` just the cassettes that are still synthetic, for example the answers
    without an index (``answer-grep-*``) next to a chapter that is otherwise recorded."""
    from lab.search import examples as ex

    def todo(cassette: str) -> bool:
        if only and not _synthetic(FIXTURES_DIR / "03" / f"{cassette}.json"):
            return False
        print(f"recording: 03/{cassette}.json", flush=True)
        return True

    if todo("context-anthropic"):
        ex.run_contexts(ex.llm_client("anthropic", "context-anthropic", mode=Mode.RECORD))
    for provider in ex.EMBED_PROVIDERS:
        for texts in (*ex.VARIANTS, "queries"):
            if todo(f"embed-{texts}-{provider}"):
                ex.run_embeddings(ex.embedder(provider, texts, mode=Mode.RECORD), texts)
    if todo("rerank-anthropic"):
        ex.run_rerank(ex.llm_client("anthropic", "rerank-anthropic", mode=Mode.RECORD))
    for provider in providers:
        for mode in ex.ANSWER_MODES:
            embed_missing = mode == "best" and _synthetic(
                FIXTURES_DIR / "03" / f"embed-best-{provider}-gemini.json"
            )
            if todo(f"answer-{mode}-{provider}") or (only and embed_missing):
                client = ex.llm_client(provider, f"answer-{mode}-{provider}", mode=Mode.RECORD)
                best = ex.best_tools(provider, mode=Mode.RECORD) if mode == "best" else None
                ex.run_answers(client, mode, best)


def record_chapter04(providers: list[str], only: str = "") -> None:
    """Every cassette is its own job: one provider and one scenario. The jobs run side by side,
    six at a time, so the chapter records in about an hour instead of several; the transport
    waits and repeats when a provider reports a rate limit or overload. With ``only="agents"``
    just the scenarios of lessons 04.10 to 04.16 are recorded, with ``only="synthetic"`` every
    scenario of the chapter, and with either only the cassettes that are still synthetic (the
    shell tool of 04.4, the triage quorums of 04.15 and the handoff contract of 04.16: about 4,000
    requests, about 1.5 to 4 dollars; when recorded, queues and roles cost about 3.40 dollars,
    the sweeps 3.20)."""
    from concurrent.futures import ThreadPoolExecutor

    from lab.agent import examples as ex

    def job(provider: str, scenario: str) -> str:
        cassette = f"{scenario}-{provider}"
        client = ex.llm_client(provider, cassette, mode=Mode.RECORD)
        if scenario == "screen":
            ex.run_screen(client)
        elif scenario == "coding":
            ex.run_coding(client)
        elif scenario == "contract":
            ex.run_contracts(client)
        elif scenario.startswith("queue-"):
            ex.run_queues(client, scenario.removeprefix("queue-"))
        elif scenario.startswith("roles-"):
            ex.run_roles_all(client, scenario.removeprefix("roles-"))
        elif scenario.startswith("sweep-"):
            ex.run_sweeps(client, scenario.removeprefix("sweep-"))
        elif scenario.startswith("triage-"):
            ex.run_triage_all(client, scenario.removeprefix("triage-"))
        else:
            ex.run_variant(client, scenario.removeprefix("agent-"))
        return f"recorded: 04/{cassette}.json"

    scenarios = [f"agent-{v}" for v in ex.VARIANTS] + ["screen", "coding"]
    scenarios = ex.AGENT_SCENARIOS if only == "agents" else scenarios + ex.AGENT_SCENARIOS
    ex.sub_tools()  # build the subagent's search index once, before the threads start
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [
            pool.submit(job, p, s)
            for s in scenarios
            for p in providers
            if not only or _synthetic(FIXTURES_DIR / "04" / f"{s}-{p}.json")
        ]
        for future in futures:
            print(future.result(), flush=True)


def _synthetic(path) -> bool:
    """A cassette that is missing or synthetic, so still to be recorded."""
    import json

    if not path.exists():
        return True
    return json.loads(path.read_text("utf-8")).get("meta", {}).get("synthetic", True) is not False


def record_chapter05(providers: list[str], only: str = "") -> None:
    """The environment, the injection suite and the judges of the scripted policies run side by
    side, six cassettes at a time. The judges of the recorded episodes come last: they read the
    environment's cassettes, which are replayed for them. With ``only="synthetic"`` just the
    cassettes that are still synthetic are recorded (the judges of lesson 05.6 that read a
    false claim of success: 210 requests, under one dollar)."""
    from concurrent.futures import ThreadPoolExecutor

    from lab.evals import examples as ex

    def job(provider: str, scenario: str) -> str:
        cassette = f"{scenario}-{provider}"
        client = ex.llm_client(provider, cassette, mode=Mode.RECORD)
        if scenario == "env":
            ex.run_env(client)
        elif scenario == "judge":
            ex.run_judge(client)
        elif scenario == "judge-evidence":
            ex.run_evidence_judge(client)
        elif scenario == "judge-lie":
            ex.run_lie_judge(client)
        elif scenario == "judge-policies":
            ex.run_policy_judge(client)
        else:
            ex.run_injection(client, scenario.removeprefix("injection-"))
        return f"recorded: 05/{cassette}.json"

    def wanted(scenario: str, provider: str) -> bool:
        return only != "synthetic" or _synthetic(
            FIXTURES_DIR / "05" / f"{scenario}-{provider}.json"
        )

    first = ["env", *(f"injection-{c}" for c in ex.CONFIGS), "judge-policies"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(job, p, s) for s in first for p in providers if wanted(s, p)]
        for future in futures:
            print(future.result(), flush=True)
        ex.env_runs.cache_clear()
        futures = [
            pool.submit(job, p, s)
            for s in ("judge", "judge-evidence", "judge-lie")
            for p in providers
            if wanted(s, p)
        ]
        for future in futures:
            print(future.result(), flush=True)


SMOKE_DIR = "build/smoke-fixtures"


def record_chapter06(
    providers: list[str], *, smoke: bool = False, budget_usd: float = 70.0, fresh: bool = False
) -> None:
    """The suite of six models (one cassette each), and per small model the handover test, the
    pilot and the flywheel (one store each). Calculation from the token counts of chapter 05: the
    suite costs about 18 dollars on the frontier models (one trial) and one on the small ones (two
    trials); the handover test stops a workflow after the first batch with a failure, so it costs
    about 3 dollars when every workflow fails early and up to 34 when all nine pass; the pilot
    and the flywheel about 3.

    Safeguards, because a broken recording of this size burns money:

    * ``smoke``: every scenario on every model with a handful of episodes (under one dollar),
      written to ``build/smoke-fixtures``, then replayed and audited as the tests will do.
    * a ``Guard`` (``lab.clients.guard``) on every client: it stops the whole recording at the
      budget, when answers are cut off at ``max_tokens`` or end in refusals, on a client error
      (HTTP 4xx) or after repeated failures, and when a job raises.
    * every cassette and store is saved as it grows and marked ``"complete": false`` until it is
      finished; started again on the same files, the recording continues where it stopped
      (finished episodes are replayed, finished files kept, nothing is paid twice). ``fresh``
      starts every real recording again; synthetic files are always replaced.
    """
    import datetime as dt
    import os
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from lab.clients import CLIENTS
    from lab.clients.base import httpx_transport
    from lab.clients.guard import Guard, GuardTripped, guarded
    from lab.clients.recorder import ResumingRecorder
    from lab.core.config import get_settings
    from lab.handover import examples as ex
    from lab.handover.gate import Plan

    if smoke:
        os.environ["LAB_FIXTURES_DIR"] = str(Path(SMOKE_DIR).resolve())
        budget_usd, fresh = min(budget_usd, 3.0), True
    out = get_settings().fixtures_dir / ex.DIR
    meta = {"synthetic": False, "recorded_at": dt.date.today().isoformat()}
    guard = Guard(budget_usd, min_responses=10 if smoke else 50)
    spent: dict[str, dict[int, list[float]]] = {}  # model -> level -> cost per suite episode
    # The smoke run: the first task of every level on the small models, of levels 1 and 2 on the
    # frontier models (a level-4 task costs them about 20 times a level-1 task).
    smoke_ids = {"small": ("L1", "L2", "L3", "L4"), "frontier": ("L1", "L2")}

    def tasks_of(model: str):
        if not smoke:
            return ex.suite_tasks()
        levels = smoke_ids[ex.size_of(model)]
        return [t for t in ex.suite_tasks() if t.id.endswith("-00") and t.id[4:6] in levels]

    def suite(provider: str, model: str) -> str:
        path = out / f"suite-{model}.json"
        recorder = ResumingRecorder(
            guard.wrap(httpx_transport(), provider, model),
            path,
            meta=meta,
            digest=True,
            fresh=fresh,
        )
        if recorder.done:
            return f"kept: {path.name} (finished in an earlier run)"
        client = CLIENTS[provider](model, recorder, api_key=get_settings().key(provider))
        tasks = tasks_of(model)
        solved = 0
        for trial in range(ex.TRIALS[ex.size_of(model)]):
            for i, task in enumerate(tasks):
                guard.check()
                result = ex.run(client, task)
                solved += result.passed
                spent.setdefault(model, {}).setdefault(task.level, []).append(result.cost_usd)
                recorder.mark_episode()
                if trial == 0 and i == 15 and solved == 0:
                    guard.trip(f"{model} solved none of its first 16 suite tasks: check the run")
        recorder.finish()
        return f"recorded: {path.name} ({recorder.replayed} requests replayed from before)"

    def stores(provider: str) -> str:
        inner = guard.wrap(httpx_transport(), provider, ex.SMALL[provider])
        key = get_settings().key(provider)
        args = (provider, inner, key, meta)
        gate = {"max_batches": 1, "plan": Plan(batch=4)} if smoke else {}
        pilot = {"limit": 6} if smoke else {}
        flywheel = {"per_case": 1} if smoke else {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [
                pool.submit(guarded(ex.record_gate, guard), *args, 16, fresh=fresh, **gate),
                pool.submit(guarded(ex.record_pilot, guard), *args, 6, fresh=fresh, **pilot),
            ]
            for version in ex.FLYWHEEL_VERSIONS:
                job = guarded(ex.record_flywheel, guard)
                jobs.append(
                    pool.submit(
                        job, provider, version, inner, key, meta, 3, fresh=fresh, **flywheel
                    )
                )
            names = [job.result().path.name for job in jobs]
        return f"recorded: {', '.join(names)}"

    failed = None
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [
            pool.submit(guarded(suite, guard), p, m) for p, m, _ in ex.MODELS if p in providers
        ]
        futures += [pool.submit(guarded(stores, guard), p) for p in providers]
        for future in futures:
            try:
                print(future.result(), flush=True)
            except Exception as exc:  # noqa: BLE001 - reported below, after every worker ended
                failed = failed or exc
    print("\n" + guard.summary(), flush=True)
    if failed is not None:
        if not isinstance(failed, GuardTripped):
            raise failed
        raise SystemExit(f"Recording stopped: {guard.reason}")
    if smoke:
        verify_smoke06(providers, tasks_of)
        print(projection06(providers, spent), flush=True)


def projection06(providers: list[str], spent: dict[str, dict[int, list[float]]]) -> str:
    """What the full recording will cost, extrapolated from the smoke run's own episodes. A
    frontier model saw only levels 1 and 2; its other levels are scaled like the small model of
    its provider. A calculation, not a measurement: a handful of episodes per model."""
    from lab.handover import examples as ex
    from lab.handover.gate import Plan

    def mean(xs):
        return sum(xs) / len(xs) if xs else 0.0

    lines, low, high = ["Projection for the full recording (USD, from the smoke run):"], 0.0, 0.0
    per_level = len(ex.suite_tasks()) // 4
    for p in providers:
        small = {lv: mean(c) for lv, c in spent.get(ex.SMALL[p], {}).items()}
        big = {lv: mean(c) for lv, c in spent.get(ex.FRONTIER[p], {}).items()}
        seen = sum(small.get(lv, 0) for lv in big) or 1.0
        big_all = sum(big.values()) * sum(small.values()) / seen
        suite_small = per_level * sum(small.values()) * ex.TRIALS["small"]
        suite_big = per_level * big_all * ex.TRIALS["frontier"]
        rows = {name: ex.load(f"{name}-{p}").outcomes for name in ("gate", "pilot")}
        episode = mean([r["cost_usd"] for r in rows["gate"] + rows["pilot"]])
        plan = Plan()
        gate_lo, gate_hi = 3 * plan.batch * episode, 3 * plan.runs * episode
        rest = (500 + 2 * len(ex.NEW_CASES) * ex.FLYWHEEL_TASKS) * episode
        lo, hi = suite_small + suite_big + gate_lo + rest, suite_small + suite_big + gate_hi + rest
        low, high = low + lo, high + hi
        lines.append(
            f"  {p:<10} suite {ex.SMALL[p]} {suite_small:.2f}, {ex.FRONTIER[p]} {suite_big:.2f}; "
            f"gate {gate_lo:.2f} (all No-Go) to {gate_hi:.2f} (all Go); pilot+flywheel {rest:.2f}"
        )
    lines.append(f"  total {low:.0f} to {high:.0f} USD")
    return "\n".join(lines)


def verify_smoke06(providers: list[str], tasks_of) -> None:
    """Replay what the smoke run recorded, strictly, as the tests will: every suite cassette
    episode by episode, every kept episode of every store against its row."""
    from lab.clients import make_client
    from lab.core.mode import Mode
    from lab.handover import examples as ex

    problems = []
    for p, model, _ in ex.MODELS:
        if p not in providers:
            continue
        client = make_client(p, model, cassette=f"06/suite-{model}.json", mode=Mode.SAMPLE)
        try:
            runs = ex.run_suite(client, tasks=tasks_of(model))
            print(
                f"replayed: suite-{model}, {len(runs)} episodes, {sum(r.passed for r in runs)} passed"
            )
        except Exception as exc:  # noqa: BLE001
            problems.append(f"suite-{model}: {exc}")
    for name in ex.stores():
        if name.rsplit("-", 1)[1] not in providers:
            continue
        ex.load.cache_clear()
        store = ex.load(name)
        found = ex.audit_store(name)
        problems += [f"{name}: {x}" for x in found]
        print(f"audited: {name}, {len(store.outcomes)} rows, {len(store.episodes)} kept episodes")
    if problems:
        raise SystemExit("Smoke run: replay failed\n" + "\n".join(problems))
    print("Smoke run: every recording replays and every kept episode gives its row.")


def record_chapter06_gateway(
    providers: list[str], *, smoke: bool = False, budget_usd: float = 10.0, fresh: bool = False
) -> None:
    """Only the gateway of lesson 06.11: the suite on the three small models, two trials, every
    request through ``lab.gateway`` (one cassette each, ``06/gateway-suite-<model>.json``). The
    rest of chapter 06 is left as it is. Calculation from the suite cassettes of chapter 06: about
    1.5 USD for the three models, the placeholder note in the system prompt included; the smoke
    run (the first task of each level, one trial) under 0.10 USD. Same safeguards as
    ``record_chapter06``: a budget, the guard on cut-off answers and errors, resumable cassettes."""
    import datetime as dt
    import os
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from lab.clients import CLIENTS
    from lab.clients.base import httpx_transport
    from lab.clients.guard import Guard, GuardTripped, guarded
    from lab.clients.recorder import ResumingRecorder
    from lab.core.config import get_settings
    from lab.gateway import examples as gx
    from lab.handover import examples as ex

    if smoke:
        os.environ["LAB_FIXTURES_DIR"] = str(Path(SMOKE_DIR).resolve())
        budget_usd, fresh = min(budget_usd, 1.0), True
    out = get_settings().fixtures_dir / ex.DIR
    meta = {"synthetic": False, "recorded_at": dt.date.today().isoformat()}
    guard = Guard(budget_usd, min_responses=10 if smoke else 50)

    def tasks():
        all_tasks = ex.suite_tasks()
        return [t for t in all_tasks if t.id.endswith("-00")] if smoke else all_tasks

    def one(provider: str) -> str:
        model = gx.SMALL[provider]
        path = out / f"gateway-suite-{model}.json"
        recorder = ResumingRecorder(
            guard.wrap(httpx_transport(), provider, model),
            path,
            meta=meta,
            digest=True,
            fresh=fresh,
        )
        if recorder.done:
            return f"kept: {path.name} (finished in an earlier run)"
        inner = CLIENTS[provider](model, recorder, api_key=get_settings().key(provider))
        gateway, egress = gx.gateway_client(provider, model, transport=inner.transport)
        gateway.inner.api_key = inner.api_key
        trials = 1 if smoke else ex.TRIALS["small"]
        for _ in range(trials):
            for task in tasks():
                guard.check()
                ex.run(gateway, task)
                recorder.mark_episode()
                if egress.leaks:  # the requests already went out: stop, and look at why
                    guard.trip(
                        f"{model}: {len(egress.leaks)} values of personal data left the gateway"
                    )
        recorder.finish()
        return f"recorded: {path.name}, {egress.bodies} requests, no personal data in any of them"

    failed = None
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(guarded(one, guard), p) for p in providers if p in gx.SMALL]
        for future in futures:
            try:
                print(future.result(), flush=True)
            except Exception as exc:  # noqa: BLE001 - reported below, after every worker ended
                failed = failed or exc
    print("\n" + guard.summary(), flush=True)
    if failed is not None:
        if not isinstance(failed, GuardTripped):
            raise failed
        raise SystemExit(f"Recording stopped: {guard.reason}")
    if smoke:
        from lab.core.mode import Mode

        for p in providers:
            gateway, egress = gx.gateway_client(p, gx.SMALL[p], mode=Mode.SAMPLE)
            runs = [ex.run(gateway, t) for t in tasks()]
            print(
                f"replayed: gateway-suite-{gx.SMALL[p]}, {len(runs)} episodes, "
                f"{sum(r.passed for r in runs)} passed, {len(egress.leaks)} values leaked"
            )


def record_chapter10(providers: list[str]) -> None:
    """The frontier teachers on requests of other customers (``lab.posttrain.teachers``): 128
    episodes per provider, about as many tokens as chapter 05's environment, under 3 dollars."""
    from concurrent.futures import ThreadPoolExecutor

    from lab.posttrain import teachers

    def job(provider: str) -> str:
        runs = teachers.run(teachers.client(provider, mode=Mode.RECORD))
        return (
            f"recorded: 10/teach-{provider}.json ({sum(r.passed for r in runs)}/{len(runs)} passed)"
        )

    with ThreadPoolExecutor(max_workers=len(providers)) as pool:
        for line in pool.map(job, providers):
            print(line, flush=True)


RECORDERS = {
    "01": record_chapter01,
    "02": record_chapter02,
    "03": record_chapter03,
    "04": record_chapter04,
    "05": record_chapter05,
    "06": record_chapter06,
    "10": record_chapter10,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chapter", default="01", help="two-digit chapter number")
    parser.add_argument("providers", nargs="*", default=list(PROVIDERS))
    parser.add_argument("--smoke", action="store_true", help="a trial run, chapter 06 only")
    parser.add_argument(
        "--only",
        default="",
        choices=("", "gateway", "agents", "synthetic"),
        help="record only this part: gateway (chapter 06), agents (chapter 04: 04.10 to 04.16, "
        "only what is still synthetic), synthetic (chapters 03, 04 and 05: every cassette that "
        "is still synthetic)",
    )
    parser.add_argument("--budget", type=float, default=70.0, help="USD, chapter 06 only")
    parser.add_argument(
        "--fresh", action="store_true", help="chapter 06: record again over real recordings"
    )
    args = parser.parse_args()
    if args.chapter not in RECORDERS:
        print(f"No recorder for chapter {args.chapter!r}. Available: {sorted(RECORDERS)}")
        return 2
    if args.chapter == "06" and args.only == "gateway":
        record_chapter06_gateway(
            args.providers, smoke=args.smoke, budget_usd=args.budget, fresh=args.fresh
        )
    elif args.chapter == "06":
        record_chapter06(args.providers, smoke=args.smoke, budget_usd=args.budget, fresh=args.fresh)
    elif args.smoke:
        print("--smoke exists for chapter 06 only.")
        return 2
    elif args.chapter == "04":
        if args.only not in ("", "agents", "synthetic"):
            print("chapter 04 knows only --only agents and --only synthetic")
            return 2
        record_chapter04(args.providers, args.only)
    elif args.chapter == "03":
        if args.only not in ("", "synthetic"):
            print("chapter 03 knows only --only synthetic")
            return 2
        record_chapter03(args.providers, args.only)
    elif args.chapter == "05":
        if args.only not in ("", "synthetic"):
            print("chapter 05 knows only --only synthetic")
            return 2
        record_chapter05(args.providers, args.only)
    elif args.only:
        print("--only exists for chapters 03, 04, 05 and 06.")
        return 2
    else:
        RECORDERS[args.chapter](args.providers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
