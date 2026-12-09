"""Re-records the chapter 01 cassettes with real API calls.

Needs ANTHROPIC_API_KEY, OPENAI_API_KEY and GEMINI_API_KEY in .env. Cost: under 5 cents.
Afterwards run ``make test``: the boss quest checks whether the real responses still meet the
goal (real models phrase things differently than the synthetic cassettes).

Usage: ``make record`` or ``uv run python scripts/record_fixtures.py [provider ...]``
"""

from __future__ import annotations

import csv
import sys

from lab.clients import Message, make_client, run_tool_loop
from lab.clients.examples import LAB_HANDBOOK, PROMPTS, PROVIDERS, TOOLS, chapter01_client
from lab.core.config import FIXTURES_DIR
from lab.core.mode import Mode


def main(providers: list[str]) -> None:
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


if __name__ == "__main__":
    main(sys.argv[1:] or list(PROVIDERS))
