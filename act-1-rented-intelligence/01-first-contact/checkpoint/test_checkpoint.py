"""Checkpoint chapter 01: First Contact.

Goal 1: The tool loop passes the fixture suite with all three providers.
Goal 2: Tool errors reach the model instead of crashing the loop.
Goal 3: The cost of every single request matches the provider's invoice to a billionth of a dollar.

Run: ``make checkpoint CHAPTER=01``
"""

import csv
import json
import re

import pytest

from lab.clients import CLIENTS, Message, ToolResult, run_tool_loop
from lab.clients.base import HttpRequest
from lab.clients.examples import LAB_HANDBOOK, PROMPTS, PROVIDERS, TOOLS, chapter01_client
from lab.core.config import FIXTURES_DIR
from lab.core.cost import cost_usd

pytestmark = pytest.mark.checkpoint


@pytest.mark.parametrize("provider", PROVIDERS)
def test_tool_loop_fixture_suite(provider):
    client = chapter01_client(provider, "tool-loop")
    res = run_tool_loop(client, [Message.user(PROMPTS["tool-loop"])], TOOLS, system=LAB_HANDBOOK)

    assert res.stopped_by == "end_turn"
    cities = {args["city"] for name, args in res.tool_trace if name == "weather"}
    assert cities == {"Berlin", "Munich"}
    assert any(name == "calculator" for name, _ in res.tool_trace), "arithmetic without calculator"
    # Models write "4 °C", "4°C" or "4 degrees Celsius"; the number and the unit must be there.
    assert re.search(r"\b4(?:\.0)?\s*(?:°\s*C|degrees? Celsius)", res.final_text), res.final_text
    # Parallel calls land in exactly one user message with two results.
    first_results = res.messages[2]
    assert first_results.role == "user" and len(first_results.content) == 2


@pytest.mark.parametrize("provider", PROVIDERS)
def test_tool_error_reaches_the_model(provider):
    client = chapter01_client(provider, "tool-error")
    res = run_tool_loop(client, [Message.user(PROMPTS["tool-error"])], TOOLS, system=LAB_HANDBOOK)

    result = res.messages[2].content[0]
    assert isinstance(result, ToolResult) and result.is_error
    assert "ZeroDivisionError" in result.content
    assert res.stopped_by == "end_turn"
    assert "zero" in res.final_text.lower()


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
    # Only file names in the failure message: pytest would otherwise print the match.
    hits = [
        path.name
        for path in (FIXTURES_DIR / "01").glob("*.json")
        if pattern.search(path.read_text("utf-8"))
    ]
    assert hits == []


def test_requests_are_reproducible():
    """Same input, same request body: a precondition for caching and cassettes."""
    a = chapter01_client("anthropic", "hello")
    msgs = [Message.user(PROMPTS["hello"])]
    r1: HttpRequest = a.build_request(msgs, system=LAB_HANDBOOK, tools=[], max_tokens=1024)
    r2: HttpRequest = a.build_request(msgs, system=LAB_HANDBOOK, tools=[], max_tokens=1024)
    assert json.dumps(r1.body, sort_keys=True) == json.dumps(r2.body, sort_keys=True)
