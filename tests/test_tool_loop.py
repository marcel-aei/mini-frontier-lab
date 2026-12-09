from lab.clients import Message, ScriptedLLM, Text, ToolCall, ToolResult, run_tool_loop
from lab.clients.examples import TOOLS, rechner, wetter


def test_parallel_calls_return_in_one_user_message():
    llm = ScriptedLLM(
        [
            [
                ToolCall("a", "wetter", {"stadt": "Berlin"}),
                ToolCall("b", "wetter", {"stadt": "Zürich"}),
            ],
            "Berlin 17 °C, Zürich 19 °C.",
        ]
    )
    res = run_tool_loop(llm, [Message.user("?")], TOOLS)
    assert res.stopped_by == "end_turn"
    results = res.messages[2]
    assert results.role == "user"
    assert [b.call_id for b in results.content] == ["a", "b"]
    assert res.tool_trace == [("wetter", {"stadt": "Berlin"}), ("wetter", {"stadt": "Zürich"})]


def test_tool_exception_becomes_error_result():
    llm = ScriptedLLM([[ToolCall("a", "wetter", {"stadt": "Atlantis"})], "Keine Daten."])
    res = run_tool_loop(llm, [Message.user("?")], TOOLS)
    result = res.messages[2].content[0]
    assert isinstance(result, ToolResult) and result.is_error
    assert "Atlantis" in result.content


def test_unknown_tool_is_reported_not_raised():
    llm = ScriptedLLM([[ToolCall("a", "teleport", {})], "Geht nicht."])
    res = run_tool_loop(llm, [Message.user("?")], TOOLS)
    assert res.messages[2].content[0].is_error


def test_max_steps_guard():
    endless = [[ToolCall(str(i), "rechner", {"ausdruck": "1+1"})] for i in range(10)]
    res = run_tool_loop(ScriptedLLM(endless), [Message.user("?")], TOOLS, max_steps=3)
    assert res.stopped_by == "max_steps"
    assert len(res.responses) == 3


def test_model_sees_schemas_every_step():
    llm = ScriptedLLM([[ToolCall("a", "rechner", {"ausdruck": "2**10"})], [Text("1024")]])
    run_tool_loop(llm, [Message.user("?")], TOOLS)
    assert all({t.name for t in r["tools"]} == {"wetter", "rechner"} for r in llm.requests)


def test_example_tools():
    assert rechner.fn("21 - 17")["ergebnis"] == 4
    assert rechner.fn("7 / 2")["ergebnis"] == 3.5
    assert wetter.fn("münchen")["temperatur_c"] == 21
    assert rechner.tool.input_schema["additionalProperties"] is False


def test_rechner_refuses_code():
    import pytest

    with pytest.raises(ValueError):
        rechner.fn("__import__('os').system('ls')")
