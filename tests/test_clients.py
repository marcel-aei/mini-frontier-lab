"""Adapter tests: build requests and parse responses, without network."""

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

NO_NET = lambda req: (_ for _ in ()).throw(AssertionError("no network in tests"))  # noqa: E731
TOOL = Tool("weather", "Weather", {"type": "object", "properties": {"city": {"type": "string"}}})
CONVO = [
    Message.user("Weather in Berlin?"),
    Message("assistant", (ToolCall("c1", "weather", {"city": "Berlin"}),)),
    Message("user", (ToolResult("c1", '{"temperature_c": 17}', "weather"),)),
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
        "content": '{"temperature_c": 17}',
    }
    assert "temperature" not in req.body  # a 400 from API version 2026-10-21 on


def test_openai_request_uses_items_and_string_arguments():
    c = OpenAIClient("gpt-6-luna", NO_NET, api_key="k")
    req = c.build_request(CONVO, system="sys", tools=[TOOL], max_tokens=10)
    kinds = [i.get("type", "message") for i in req.body["input"]]
    assert kinds == ["message", "function_call", "function_call_output"]
    assert json.loads(req.body["input"][1]["arguments"]) == {"city": "Berlin"}
    assert req.body["instructions"] == "sys"


def test_gemini_request_uses_model_role_and_parts():
    c = GeminiClient("gemini-3.5-flash-lite", NO_NET, api_key="k")
    req = c.build_request(CONVO, system="sys", tools=[TOOL], max_tokens=10)
    assert req.url.endswith("gemini-3.5-flash-lite:generateContent")
    assert [x["role"] for x in req.body["contents"]] == ["user", "model", "user"]
    assert "functionResponse" in req.body["contents"][2]["parts"][0]


def test_gemini_parameters_drop_fields_the_api_rejects():
    # Gemini answers HTTP 400 "Unknown name additionalProperties" for strict schemas.
    from lab.clients.examples import TOOLS
    from lab.clients.gemini import SCHEMA_FIELDS, gemini_schema

    c = GeminiClient("gemini-3.5-flash-lite", NO_NET, api_key="k")
    req = c.build_request(CONVO, system="sys", tools=[t.tool for t in TOOLS], max_tokens=10)

    def keys(schema):
        yield from schema
        for sub in schema.get("properties", {}).values():
            yield from keys(sub)
        if "items" in schema:
            yield from keys(schema["items"])

    for decl in req.body["tools"][0]["functionDeclarations"]:
        assert set(keys(decl["parameters"])) <= SCHEMA_FIELDS
        assert decl["parameters"]["required"]
    assert gemini_schema(
        {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "unit": {"type": ["string", "null"], "const": "C"},
                "days": {"type": "array", "items": {"type": "integer", "additionalProperties": 1}},
            },
            "additionalProperties": False,
        }
    ) == {
        "type": "object",
        "properties": {
            "unit": {"type": "string", "nullable": True, "enum": ["C"]},
            "days": {"type": "array", "items": {"type": "integer"}},
        },
    }


def test_gemini_sends_the_thought_signature_back():
    # Gemini 3 rejects a follow-up request whose function call lost its thoughtSignature.
    c = GeminiClient("gemini-3.5-flash-lite", NO_NET, api_key="k")
    part = {"functionCall": {"name": "weather", "args": {"city": "Berlin"}}}
    data = {"candidates": [{"content": {"parts": [{**part, "thoughtSignature": "sig"}, part]}}]}
    resp = c.parse_response(data)
    req = c.build_request(
        [Message.user("Weather?"), Message("assistant", resp.content)],
        system=None,
        tools=[TOOL],
        max_tokens=10,
    )
    first, second = req.body["contents"][1]["parts"]
    assert first["thoughtSignature"] == "sig"
    assert "thoughtSignature" not in second


def test_local_chat_completions_shape():
    c = LocalClient("qwen", NO_NET)
    req = c.build_request(CONVO, system="sys", tools=[TOOL], max_tokens=10)
    roles = [m["role"] for m in req.body["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_usage_is_normalized_to_uncached_input(provider):
    """input_tokens + cache = prompt length, however the provider counts."""
    path = FIXTURES_DIR / "01" / f"tool-loop-{provider}.json"
    data = json.loads(path.read_text("utf-8"))
    client = make_client(provider, cassette=f"01/tool-loop-{provider}.json")
    raw = data["interactions"][1]["response"]
    second = client.parse_response(raw)
    # The prompt length as each provider reports it in its raw usage fields.
    if provider == "anthropic":
        u = raw["usage"]
        total = u["input_tokens"] + u["cache_read_input_tokens"] + u["cache_creation_input_tokens"]
    elif provider == "openai":
        total = raw["usage"]["input_tokens"]  # includes cached tokens
    else:
        total = raw["usageMetadata"]["promptTokenCount"]  # includes cached tokens
    assert second.usage.cache_read_tokens > 0
    assert second.usage.prompt_tokens == total


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_hello_replays(provider):
    from lab.clients.examples import LAB_HANDBOOK, PROMPTS, chapter01_client

    client = chapter01_client(provider, "hello")
    resp = client.complete([Message.user(PROMPTS["hello"])], system=LAB_HANDBOOK)
    assert "token" in resp.text
    assert resp.stop_reason == "end_turn"
    assert resp.cost_usd > 0


def test_strict_replay_detects_changed_request():
    transport = ReplayTransport(FIXTURES_DIR / "01" / "hello-anthropic.json")
    client = AnthropicClient("claude-haiku-5-5", transport, cache_system=True)
    with pytest.raises(CassetteMismatch, match="body differs"):
        client.complete([Message.user("A different question")], system="another prompt")


def test_sample_mode_requires_cassette():
    with pytest.raises(ValueError, match="cassette"):
        make_client("anthropic")


def test_text_helpers():
    m = Message("assistant", (Text("a"), ToolCall("1", "x", {}), Text("b")))
    assert m.text == "ab"
