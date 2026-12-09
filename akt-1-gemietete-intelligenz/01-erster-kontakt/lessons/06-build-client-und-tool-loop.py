"""01.6 · Build-Session: Client und Tool-Loop ohne SDK (30 bis 45 Minuten).

Im Video bauen wir ``lab.clients`` Schritt für Schritt auf dem Branch ``stage/01-erster-kontakt``.
Dieses Skript ist die Abnahme am Ende: Es fährt alle drei Anbieter durch denselben Tool-Loop,
druckt die rohen Anfragen und rechnet die Kosten gegen die Abrechnung.

    uv run python akt-1-gemietete-intelligenz/01-erster-kontakt/lessons/06-build-client-und-tool-loop.py

Ohne Key läuft es gegen die Kassetten in ``data/fixtures/01``. Mit ``EXTERNAL_MODE=live`` und
Keys in ``.env`` gegen die echten APIs (Kosten: unter einem Cent).

Ablauf im Video, ein Commit pro Schritt:

1. ``base.py``: gemeinsame Typen (Message, Block, Tool, Response, Usage).
2. ``anthropic.py``: build_request und parse_response, getestet gegen eine Kassette.
3. ``openai.py`` und ``gemini.py``: dieselben zwei Funktionen, andere Dialekte.
4. ``recorder.py``: Kassetten aufnehmen und strikt abspielen.
5. ``tools.py``: der Loop, Fehler als is_error, Schrittlimit.
6. ``core/cost.py``: Kosten pro Antwort, Boss-Quest grün.
"""

from __future__ import annotations

import csv
import json

from lab.clients import Message, run_tool_loop
from lab.clients.examples import LAB_HANDBUCH, PROMPTS, PROVIDERS, TOOLS, chapter01_client
from lab.core.config import FIXTURES_DIR, get_settings


def show_raw_request(provider: str) -> None:
    client = chapter01_client(provider, "tool-loop")
    req = client.build_request(
        [Message.user(PROMPTS["tool-loop"])],
        system="(Systemprompt)",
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
            client, [Message.user(PROMPTS["tool-loop"])], TOOLS, system=LAB_HANDBUCH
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
    print(f"Modus: {settings.mode.value}\n")
    print("Schritt 1: Dieselbe Frage in drei Dialekten\n")
    for provider in PROVIDERS:
        show_raw_request(provider)

    print("Schritt 2: Derselbe Loop für alle\n")
    results = run_all()
    header = f"{'Anbieter':<10} {'Schritte':>8} {'Prompt-Tok':>10} {'Cache':>6} {'Out':>5} {'Latenz':>7} {'USD':>10} {'Rechnung':>10}"
    print(header)
    print("-" * len(header))
    for provider, res in results.items():
        u = res.usage
        latency = sum(r.latency_s for r in res.responses)
        print(
            f"{provider:<10} {len(res.responses):>8} {u.prompt_tokens:>10} {u.cache_read_tokens:>6} "
            f"{u.output_tokens:>5} {latency:>6.2f}s {res.cost_usd:>10.6f} {invoice_total(provider):>10.6f}"
        )
    print("\nAntwort (anthropic):", results["anthropic"].final_text)
    print("Tool-Spur:", results["anthropic"].tool_trace)


if __name__ == "__main__":
    main()
