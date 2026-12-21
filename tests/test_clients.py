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
from lab.core.cost import cost_usd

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


# One response per provider with 1000 prompt tokens, 800 of them read from the cache.
CACHED_RAW = {
    "anthropic": {
        "usage": {
            "input_tokens": 200,
            "cache_read_input_tokens": 800,
            "cache_creation_input_tokens": 0,
            "output_tokens": 50,
            "output_tokens_details": {"thinking_tokens": 30},
        }
    },
    "openai": {
        "usage": {
            "input_tokens": 1000,
            "input_tokens_details": {"cached_tokens": 800},
            "output_tokens": 50,
            "output_tokens_details": {"reasoning_tokens": 30},
        }
    },
    "gemini": {
        "usageMetadata": {
            "promptTokenCount": 1000,
            "cachedContentTokenCount": 800,
            "candidatesTokenCount": 20,
            "thoughtsTokenCount": 30,
        }
    },
}


def _raw_prompt_tokens(provider, raw):
    """The prompt length as each provider reports it in its raw usage fields."""
    if provider == "anthropic":
        u = raw["usage"]
        return u["input_tokens"] + u["cache_read_input_tokens"] + u["cache_creation_input_tokens"]
    if provider == "openai":
        return raw["usage"]["input_tokens"]  # includes cached tokens
    return raw["usageMetadata"]["promptTokenCount"]  # includes cached tokens


def test_openai_call_cut_off_inside_its_arguments_does_not_raise():
    """A response cut off at max_output_tokens can end inside a function call's JSON."""
    client = make_client("openai", cassette="01/tool-loop-openai.json")
    raw = {
        "status": "incomplete",
        "output": [
            {
                "type": "function_call",
                "call_id": "c1",
                "name": "add_note",
                "arguments": '{"ticket": "T-1',
            }
        ],
    }
    call = client.parse_response(raw).tool_calls[0]
    assert call.arguments == {"unparsed_arguments": '{"ticket": "T-1'}


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_usage_is_normalized_to_uncached_input(provider):
    """input_tokens counts only uncached input, however the provider counts."""
    client = make_client(provider, cassette=f"01/tool-loop-{provider}.json")
    usage = client.parse_response(CACHED_RAW[provider]).usage
    assert (usage.input_tokens, usage.cache_read_tokens) == (200, 800)
    assert usage.prompt_tokens == 1000
    assert (usage.output_tokens, usage.reasoning_tokens) == (50, 30)


def test_openai_cache_writes_are_billed_as_writes():
    """Newer OpenAI models report cache writes inside input_tokens and bill them at 1.25x."""
    client = make_client("openai", cassette="01/tool-loop-openai.json")
    raw = {
        "usage": {
            "input_tokens": 1333,
            "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 1330},
            "output_tokens": 47,
        }
    }
    usage = client.parse_response(raw).usage
    assert (usage.input_tokens, usage.cache_write_tokens, usage.prompt_tokens) == (3, 1330, 1333)
    expected = (3 * 0.10 + 1330 * 0.10 * 1.25 + 47 * 0.50) / 1e6
    assert cost_usd(usage, "gpt-6-luna") == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("provider", ["anthropic", "openai", "gemini"])
def test_usage_matches_every_recorded_response(provider):
    # Real responses may or may not hit the cache; the sum must match either way.
    client = make_client(provider, cassette=f"01/tool-loop-{provider}.json")
    for path in sorted((FIXTURES_DIR / "01").glob(f"*-{provider}.json")):
        for it in json.loads(path.read_text("utf-8"))["interactions"]:
            raw = it["response"]
            assert client.parse_response(raw).usage.prompt_tokens == _raw_prompt_tokens(
                provider, raw
            ), path.name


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


def test_transport_retries_temporary_errors(monkeypatch):
    import httpx

    from lab.clients.base import HttpRequest, httpx_transport

    replies = [httpx.Response(529, text="overloaded"), httpx.Response(429, headers={"retry-after": "0"}),
               httpx.Response(200, json={"ok": True})]  # fmt: skip
    calls = []

    def post(url, headers, json, timeout):
        calls.append(url)
        return replies[len(calls) - 1]

    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr("time.sleep", lambda s: None)
    data, _ = httpx_transport(retries=3)(HttpRequest("https://example.invalid", {}, {}))
    assert data == {"ok": True} and len(calls) == 3
    calls.clear()
    replies[:] = [httpx.Response(400, text="bad request")]
    with pytest.raises(RuntimeError, match="HTTP 400"):
        httpx_transport()(HttpRequest("https://example.invalid", {}, {}))
    assert len(calls) == 1
