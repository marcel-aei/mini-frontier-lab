"""Re-records the cassettes of a chapter with real API calls.

Needs ANTHROPIC_API_KEY, OPENAI_API_KEY and GEMINI_API_KEY, from ``.env`` locally or from the
repository secrets in the workflow "Record fixtures". Cost for chapter 01: under 5 cents, for
chapter 02 (about 1.9 million tokens on the three small default models): under one dollar,
chapter 03 (about 1,200 requests, 1.1 million tokens): under one dollar, chapter 04 (about 5,000
requests, about 15 million tokens, most of them in the design with every document in the
prompt): under 5 dollars, chapter 05 (about 7,000 requests, the environment first, then the
judges of its episodes): under 5 dollars, chapter 06 (the suite on three small and three
frontier models, then the handover test, the pilot and the flywheel on the small models; about
40 to 80 dollars, most of it the frontier models): see ``record_chapter06``.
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


def record_chapter03(providers: list[str]) -> None:
    """Contexts and reranking with Anthropic, embeddings with OpenAI and Gemini, answers with
    all three. Order matters: the embeddings of the contextual chunks need the contexts."""
    from lab.search import examples as ex

    def note(cassette: str) -> str:
        print(f"recording: 03/{cassette}.json", flush=True)
        return cassette

    ex.run_contexts(ex.llm_client("anthropic", note("context-anthropic"), mode=Mode.RECORD))
    for provider in ex.EMBED_PROVIDERS:
        for texts in (*ex.VARIANTS, "queries"):
            client = ex.embedder(provider, texts, mode=Mode.RECORD)
            note(f"embed-{texts}-{provider}")
            ex.run_embeddings(client, texts)
    ex.run_rerank(ex.llm_client("anthropic", note("rerank-anthropic"), mode=Mode.RECORD))
    for provider in providers:
        for mode in ("rag", "agent"):
            client = ex.llm_client(provider, note(f"answer-{mode}-{provider}"), mode=Mode.RECORD)
            ex.run_answers(client, mode)


def record_chapter04(providers: list[str]) -> None:
    """Every cassette is its own job: one provider and one scenario. The jobs run side by side,
    six at a time, so the chapter records in about an hour instead of several; the transport
    waits and repeats when a provider reports a rate limit or overload."""
    from concurrent.futures import ThreadPoolExecutor

    from lab.agent import examples as ex

    def job(provider: str, scenario: str) -> str:
        cassette = f"{scenario}-{provider}"
        client = ex.llm_client(provider, cassette, mode=Mode.RECORD)
        if scenario == "screen":
            ex.run_screen(client)
        elif scenario == "coding":
            ex.run_coding(client)
        else:
            ex.run_variant(client, scenario.removeprefix("agent-"))
        return f"recorded: 04/{cassette}.json"

    scenarios = [f"agent-{v}" for v in ex.VARIANTS] + ["screen", "coding"]
    ex.sub_tools()  # build the subagent's search index once, before the threads start
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(job, p, s) for s in scenarios for p in providers]
        for future in futures:
            print(future.result(), flush=True)


def record_chapter05(providers: list[str]) -> None:
    """The environment, the injection suite and the judges of the scripted policies run side by
    side, six cassettes at a time. The judges of the recorded episodes come last: they read the
    environment's cassettes, which are replayed for them."""
    from concurrent.futures import ThreadPoolExecutor

    from lab.evals import examples as ex

    def job(provider: str, scenario: str) -> str:
        cassette = f"{scenario}-{provider}"
        client = ex.llm_client(provider, cassette, mode=Mode.RECORD)
        if scenario == "env":
            ex.run_env(client)
        elif scenario == "judge":
            ex.run_judge(client)
        elif scenario == "judge-policies":
            ex.run_policy_judge(client)
        else:
            ex.run_injection(client, scenario.removeprefix("injection-"))
        return f"recorded: 05/{cassette}.json"

    first = ["env", *(f"injection-{c}" for c in ex.CONFIGS), "judge-policies"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = [pool.submit(job, p, s) for s in first for p in providers]
        for future in futures:
            print(future.result(), flush=True)
        ex.env_runs.cache_clear()
        futures = [pool.submit(job, p, "judge") for p in providers]
        for future in futures:
            print(future.result(), flush=True)


def record_chapter06(providers: list[str]) -> None:
    """The suite of six models (one cassette each), and per small model the handover test, the
    pilot and the flywheel (one store each). The handover test runs its batches 16 episodes at a
    time and stops a workflow after the first batch with a failure, so its cost depends on the
    models: at most 9,000 episodes per small model, a few hundred when every workflow fails
    early. Calculation from the token counts of chapter 05: the suite costs about 36 dollars on
    the frontier models and one on the small ones; a full handover test about 10 dollars for
    Haiku, 4 for GPT and 20 for Gemini Flash-Lite; the pilot and the flywheel about 3."""
    import datetime as dt
    from concurrent.futures import ThreadPoolExecutor

    from lab.handover import examples as ex

    meta = {"synthetic": False, "recorded_at": dt.date.today().isoformat()}

    def suite(provider: str, model: str) -> str:
        ex.run_suite(ex.suite_client(provider, model, mode=Mode.RECORD))
        return f"recorded: 06/suite-{model}.json"

    def stores(provider: str) -> str:
        inner, key = ex.live_inner(provider)
        with ThreadPoolExecutor(max_workers=3) as pool:
            jobs = [pool.submit(ex.record_gate, provider, inner, key, meta, 16)]
            jobs.append(pool.submit(ex.record_pilot, provider, inner, key, meta, 6))
            for version in ex.FLYWHEEL_VERSIONS:
                jobs.append(pool.submit(ex.record_flywheel, provider, version, inner, key, meta, 3))
            names = [job.result().path.name for job in jobs]
        return f"recorded: 06/{', '.join(names)}"

    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(suite, p, m) for p, m, _ in ex.MODELS if p in providers]
        futures += [pool.submit(stores, p) for p in providers]
        for future in futures:
            print(future.result(), flush=True)


RECORDERS = {
    "01": record_chapter01,
    "02": record_chapter02,
    "03": record_chapter03,
    "04": record_chapter04,
    "05": record_chapter05,
    "06": record_chapter06,
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chapter", default="01", help="two-digit chapter number")
    parser.add_argument("providers", nargs="*", default=list(PROVIDERS))
    args = parser.parse_args()
    if args.chapter not in RECORDERS:
        print(f"No recorder for chapter {args.chapter!r}. Available: {sorted(RECORDERS)}")
        return 2
    RECORDERS[args.chapter](args.providers)
    return 0


if __name__ == "__main__":
    sys.exit(main())
