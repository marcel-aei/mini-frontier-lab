"""01.6 · Build session: client and tool loop without an SDK.

The branch ``stage/01-first-contact`` builds ``lab.clients`` in six commits. Check it out with
``make stage CHAPTER=01``. Every commit turns another group of tests green:

1. Start: shared types in ``base.py``, empty adapters, empty cost and loop functions. Red tests.
2. Anthropic: ``build_request``, ``parse_response`` and ``HttpClient.complete``. The recorded
   hello request replays.
3. OpenAI, Gemini and local servers: the same two functions in three more dialects.
4. Cost per response in ``core/cost.py``.
5. The tool loop in ``tools.py``: all results in one message, errors as ``is_error``, step limit.
6. Usage normalization: OpenAI and Gemini count cached tokens inside the input. Subtracting them
   makes every cost match the invoice, and the checkpoint is green.

This script is the acceptance run at the end: it sends all three providers through the same
tool loop, prints the raw requests and compares the cost with the invoice.

    uv run python act-1-rented-intelligence/01-first-contact/lessons/06-build-client-and-tool-loop.py

Without a key it runs against the cassettes in ``data/fixtures/01``. With ``EXTERNAL_MODE=live``
and keys in ``.env`` it runs against the real APIs (cost: less than one cent).

Exercise: add a fourth dialect, a local OpenAI-compatible server. Reference solution:
``solutions/ex05_local_server.py``.
"""

from __future__ import annotations

import csv
import json

from lab.clients import Message, run_tool_loop
from lab.clients.examples import LAB_HANDBOOK, PROMPTS, PROVIDERS, TOOLS, chapter01_client
from lab.core.config import FIXTURES_DIR, get_settings


def show_raw_request(provider: str) -> None:
    client = chapter01_client(provider, "tool-loop")
    req = client.build_request(
        [Message.user(PROMPTS["tool-loop"])],
        system="(system prompt)",
        tools=[TOOLS[0].tool],
        max_tokens=1024,
    )
    body = json.dumps(req.body, ensure_ascii=False, indent=1)
    print(f"--- {provider}: POST {req.url}\n{body[:700]}{' ...' if len(body) > 700 else ''}\n")


def run_all() -> dict:
    results = {}
    for provider in PROVIDERS:
        client = chapter01_client(provider, "tool-loop")
        results[provider] = run_tool_loop(
            client, [Message.user(PROMPTS["tool-loop"])], TOOLS, system=LAB_HANDBOOK
        )
    return results


def invoice_total(provider: str) -> float:
    with (FIXTURES_DIR / "01" / "billing.csv").open(encoding="utf-8") as f:
        return sum(
            float(r["usd"])
            for r in csv.DictReader(f)
            if r["cassette"] == f"01/tool-loop-{provider}.json"
        )


def main() -> None:
    settings = get_settings()
    print(f"Mode: {settings.mode.value}\n")
    print("Step 1: the same question in three dialects\n")
    for provider in PROVIDERS:
        show_raw_request(provider)

    print("Step 2: the same loop for everyone\n")
    results = run_all()
    header = f"{'Provider':<10} {'Steps':>8} {'Prompt tok':>10} {'Cache':>6} {'Out':>5} {'Latency':>7} {'USD':>10} {'Invoice':>10}"
    print(header)
    print("-" * len(header))
    for provider, res in results.items():
        u = res.usage
        latency = sum(r.latency_s for r in res.responses)
        print(
            f"{provider:<10} {len(res.responses):>8} {u.prompt_tokens:>10} {u.cache_read_tokens:>6} "
            f"{u.output_tokens:>5} {latency:>6.2f}s {res.cost_usd:>10.6f} {invoice_total(provider):>10.6f}"
        )
    print("\nAnswer (anthropic):", results["anthropic"].final_text)
    print("Tool trace:", results["anthropic"].tool_trace)


if __name__ == "__main__":
    main()
