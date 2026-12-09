"""Boss-Quest Kapitel 01: Erster Kontakt.

Ziel 1: Der Tool-Loop besteht die Fixture-Suite bei allen drei Anbietern.
Ziel 2: Werkzeugfehler kommen beim Modell an, statt den Loop abstürzen zu lassen.
Ziel 3: Die Kosten jeder einzelnen Anfrage stimmen mit der Abrechnung des Anbieters überein,
        auf einen Milliardstel Dollar genau.

Starten: ``make quest KAPITEL=01``
"""

import csv
import json
import re

import pytest

from lab.clients import CLIENTS, Message, ToolResult, run_tool_loop
from lab.clients.base import HttpRequest
from lab.clients.examples import LAB_HANDBUCH, PROMPTS, PROVIDERS, TOOLS, chapter01_client
from lab.core.config import FIXTURES_DIR
from lab.core.cost import cost_usd

pytestmark = pytest.mark.boss


@pytest.mark.parametrize("provider", PROVIDERS)
def test_tool_loop_fixture_suite(provider):
    client = chapter01_client(provider, "tool-loop")
    res = run_tool_loop(client, [Message.user(PROMPTS["tool-loop"])], TOOLS, system=LAB_HANDBUCH)

    assert res.stopped_by == "end_turn"
    cities = {args["stadt"] for name, args in res.tool_trace if name == "wetter"}
    assert cities == {"Berlin", "München"}
    assert any(name == "rechner" for name, _ in res.tool_trace), "Rechnung ohne Rechner"
    assert re.search(r"\b4\s*°C", res.final_text), res.final_text
    # Parallele Aufrufe landen in genau einer user-Nachricht mit zwei Ergebnissen.
    first_results = res.messages[2]
    assert first_results.role == "user" and len(first_results.content) == 2


@pytest.mark.parametrize("provider", PROVIDERS)
def test_tool_error_reaches_the_model(provider):
    client = chapter01_client(provider, "tool-error")
    res = run_tool_loop(client, [Message.user(PROMPTS["tool-error"])], TOOLS, system=LAB_HANDBUCH)

    result = res.messages[2].content[0]
    assert isinstance(result, ToolResult) and result.is_error
    assert "ZeroDivisionError" in result.content
    assert res.stopped_by == "end_turn"
    assert "null" in res.final_text.lower()


def _billing_rows():
    with (FIXTURES_DIR / "01" / "billing.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("row", _billing_rows(), ids=lambda r: f"{r['cassette']}#{r['request']}")
def test_cost_matches_invoice(row):
    data = json.loads((FIXTURES_DIR / row["cassette"]).read_text("utf-8"))
    interaction = data["interactions"][int(row["request"])]
    provider = next(p for p in PROVIDERS if p in interaction["url"])
    client = CLIENTS[provider](row["model"], transport=None)
    resp = client.parse_response(interaction["response"])

    assert cost_usd(resp.usage, resp.model) == pytest.approx(float(row["usd"]), abs=1e-9)


def test_fixtures_contain_no_secrets():
    pattern = re.compile(r"(sk-[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|x-api-key)")
    for path in (FIXTURES_DIR / "01").glob("*.json"):
        assert not pattern.search(path.read_text("utf-8")), path.name


def test_requests_are_reproducible():
    """Gleiche Eingabe, gleicher Request-Body: Voraussetzung für Caching und Kassetten."""
    a = chapter01_client("anthropic", "hallo")
    msgs = [Message.user(PROMPTS["hallo"])]
    r1: HttpRequest = a.build_request(msgs, system=LAB_HANDBUCH, tools=TOOLS[:0], max_tokens=1024)
    r2: HttpRequest = a.build_request(msgs, system=LAB_HANDBUCH, tools=TOOLS[:0], max_tokens=1024)
    assert json.dumps(r1.body, sort_keys=True) == json.dumps(r2.body, sort_keys=True)
