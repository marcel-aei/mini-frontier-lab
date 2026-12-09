"""Adapter-Tests: Anfrage bauen und Antwort parsen, ohne Netz."""

import json

import pytest

from lab.clients import (
    AnthropicClient,
    GeminiClient,
    LocalClient,
    Message,
    OpenAIClient,
    Text,
    Tool,
    ToolCall,
    ToolResult,
    make_client,
)
from lab.clients.recorder import CassetteMismatch, ReplayTransport
from lab.core.config import FIXTURES_DIR

NO_NET = lambda req: (_ for _ in ()).throw(AssertionError("kein Netz in Tests"))  # noqa: E731
TOOL = Tool("wetter", "Wetter", {"type": "object", "properties": {"stadt": {"type": "string"}}})
CONVO = [
    Message.user("Wetter in Berlin?"),
    Message("assistant", (ToolCall("c1", "wetter", {"stadt": "Berlin"}),)),
    Message("user", (ToolResult("c1", '{"temperatur_c": 17}', "wetter"),)),
]


def test_anthropic_request_shape():
    c = AnthropicClient("claude-haiku-5-5", NO_NET, api_key="k", cache_system=True)
    req = c.build_request(CONVO, system="sys", tools=[TOOL], max_tokens=10)
    assert req.headers["anthropic-version"] == "2026-10-21"
    assert req.body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req.body["messages"][1]["content"][0]["type"] == "tool_use"
    assert req.body["messages"][2]["content"][0] == {
        "type": "tool_result",
        "tool_use_id": "c1",
        "content": '{"temperatur_c": 17}',
    }
    assert "temperature" not in req.body  # ab API-Version 2026-10-21 ein 400


def test_openai_request_uses_items_and_string_arguments():
    c = OpenAIClient("gpt-6-luna", NO_NET, api_key="k")
    req = c.build_request(CONVO, system="sys", tools=[TOOL], max_tokens=10)
    kinds = [i.get("type", "message") for i in req.body["input"]]
    assert kinds == ["message", "function_call", "function_call_output"]
    assert json.loads(req.body["input"][1]["arguments"]) == {"stadt": "Berlin"}
    assert req.body["instructions"] == "sys"


def test_gemini_request_uses_model_role_and_parts():
    c = GeminiClient("gemini-3.5-flash-lite", NO_NET, api_key="k")
    req = c.build_request(CONVO, system="sys", tools=[TOOL], max_tokens=10)
    assert req.url.endswith("gemini-3.5-flash-lite:generateContent")
    assert [x["role"] for x in req.body["contents"]] == ["user", "model", "user"]
    assert "functionResponse" in req.body["contents"][2]["parts"][0]


def test_local_chat_completions_shape():
    c = LocalClient("qwen", NO_NET)
    req = c.build_request(CONVO, system="sys", tools=[TOOL], max_tokens=10)
    roles = [m["role"] for m in req.body["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_usage_is_normalized_to_uncached_input(provider):
    """input_tokens + cache = Prompt-Länge, egal wie der Anbieter zählt."""
    path = FIXTURES_DIR / "01" / f"tool-loop-{provider}.json"
    data = json.loads(path.read_text("utf-8"))
    client = make_client(provider, cassette=f"01/tool-loop-{provider}.json")
    second = client.parse_response(data["interactions"][1]["response"])
    assert second.usage.cache_read_tokens > 0
    assert second.usage.input_tokens < second.usage.prompt_tokens


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_hallo_replays(provider):
    from lab.clients.examples import LAB_HANDBUCH, PROMPTS, chapter01_client

    client = chapter01_client(provider, "hallo")
    resp = client.complete([Message.user(PROMPTS["hallo"])], system=LAB_HANDBUCH)
    assert "Token" in resp.text
    assert resp.stop_reason == "end_turn"
    assert resp.cost_usd > 0


def test_strict_replay_detects_changed_request():
    transport = ReplayTransport(FIXTURES_DIR / "01" / "hallo-anthropic.json")
    client = AnthropicClient("claude-haiku-5-5", transport, cache_system=True)
    with pytest.raises(CassetteMismatch, match="Body weicht ab"):
        client.complete([Message.user("Eine andere Frage")], system="anderer Prompt")


def test_sample_mode_requires_cassette():
    with pytest.raises(ValueError, match="cassette"):
        make_client("anthropic")


def test_text_helpers():
    m = Message("assistant", (Text("a"), ToolCall("1", "x", {}), Text("b")))
    assert m.text == "ab"
