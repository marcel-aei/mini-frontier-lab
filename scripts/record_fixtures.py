"""Nimmt die Kassetten von Kapitel 01 mit echten API-Aufrufen neu auf.

Braucht ANTHROPIC_API_KEY, OPENAI_API_KEY und GEMINI_API_KEY in .env. Kosten: unter 5 Cent.
Danach ``make test`` laufen lassen: Die Boss-Quest prüft, ob die echten Antworten das Ziel
weiterhin erfüllen (echte Modelle formulieren anders als die synthetischen Kassetten).

Aufruf: ``make record`` oder ``uv run python scripts/record_fixtures.py [anbieter ...]``
"""

from __future__ import annotations

import csv
import sys

from lab.clients import Message, make_client, run_tool_loop
from lab.clients.examples import LAB_HANDBUCH, PROMPTS, PROVIDERS, TOOLS, chapter01_client
from lab.core.config import FIXTURES_DIR
from lab.core.mode import Mode


def main(providers: list[str]) -> None:
    for provider in providers:
        for scenario in ("hallo", "tool-loop", "tool-error"):
            client = chapter01_client(provider, scenario, mode=Mode.RECORD)
            msgs = [Message.user(PROMPTS[scenario])]
            if scenario == "hallo":
                client.complete(msgs, system=LAB_HANDBUCH)
            else:
                run_tool_loop(client, msgs, TOOLS, system=LAB_HANDBUCH)
            print(f"aufgenommen: 01/{scenario}-{provider}.json")
    if "anthropic" in providers:
        for effort in ("low", "medium", "high"):
            client = make_client(
                "anthropic",
                cassette=f"01/effort-{effort}-anthropic.json",
                mode=Mode.RECORD,
                effort=effort,
            )
            client.complete([Message.user("Wie viele Primzahlen gibt es unter 100?")])
            print(f"aufgenommen: 01/effort-{effort}-anthropic.json")

    sys.path.insert(0, str(FIXTURES_DIR.parents[1] / "scripts"))
    from make_synthetic_fixtures import billing_rows

    rows = billing_rows()
    with (FIXTURES_DIR / "01" / "billing.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cassette", "request", "model", "usd"])
        w.writeheader()
        w.writerows(rows)
    print(f"billing.csv neu berechnet ({len(rows)} Zeilen)")


if __name__ == "__main__":
    main(sys.argv[1:] or list(PROVIDERS))
