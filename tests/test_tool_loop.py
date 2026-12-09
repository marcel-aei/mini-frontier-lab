from lab.clients import Message, ScriptedLLM, Text, ToolCall, ToolResult, run_tool_loop
from lab.clients.examples import TOOLS, calculator, weather


def test_parallel_calls_return_in_one_user_message():
    llm = ScriptedLLM(
        [
            [
                ToolCall("a", "weather", {"city": "Berlin"}),
                ToolCall("b", "weather", {"city": "Zurich"}),
            ],
            "Berlin 17 °C, Zurich 19 °C.",
        ]
    )
    res = run_tool_loop(llm, [Message.user("?")], TOOLS)
    assert res.stopped_by == "end_turn"
    results = res.messages[2]
    assert results.role == "user"
    assert [b.call_id for b in results.content] == ["a", "b"]
    assert res.tool_trace == [("weather", {"city": "Berlin"}), ("weather", {"city": "Zurich"})]


def test_tool_exception_becomes_error_result():
    llm = ScriptedLLM([[ToolCall("a", "weather", {"city": "Atlantis"})], "No data."])
    res = run_tool_loop(llm, [Message.user("?")], TOOLS)
    result = res.messages[2].content[0]
    assert isinstance(result, ToolResult) and result.is_error
    assert "Atlantis" in result.content


def test_unknown_tool_is_reported_not_raised():
    llm = ScriptedLLM([[ToolCall("a", "teleport", {})], "Not possible."])
    res = run_tool_loop(llm, [Message.user("?")], TOOLS)
    assert res.messages[2].content[0].is_error


def test_max_steps_guard():
    endless = [[ToolCall(str(i), "calculator", {"expression": "1+1"})] for i in range(10)]
    res = run_tool_loop(ScriptedLLM(endless), [Message.user("?")], TOOLS, max_steps=3)
    assert res.stopped_by == "max_steps"
    assert len(res.responses) == 3


def test_model_sees_schemas_every_step():
    llm = ScriptedLLM([[ToolCall("a", "calculator", {"expression": "2**10"})], [Text("1024")]])
    run_tool_loop(llm, [Message.user("?")], TOOLS)
    assert all({t.name for t in r["tools"]} == {"weather", "calculator"} for r in llm.requests)


def test_example_tools():
    assert calculator.fn("21 - 17")["result"] == 4
    assert calculator.fn("7 / 2")["result"] == 3.5
    assert weather.fn("munich")["temperature_c"] == 21
    assert calculator.tool.input_schema["additionalProperties"] is False


def test_calculator_refuses_code():
    import pytest

    with pytest.raises(ValueError):
        calculator.fn("__import__('os').system('ls')")
