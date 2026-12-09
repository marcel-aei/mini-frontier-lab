"""Solution to exercise 01.4: a new tool and three loop paths, without any API.

1. Write a tool ``to_fahrenheit`` with ``function_tool``.
2. Script the model with ``ScriptedLLM``: it asks for the weather in Zurich and converts it.
3. Check the error path: a call to a tool that does not exist reaches the model as ``is_error``.
4. Check the guard: a model that never stops calling tools ends at ``max_steps``.

    uv run python act-1-rented-intelligence/01-first-contact/solutions/ex04_new_tool.py
"""

from __future__ import annotations

import json

from lab.clients import Message, ToolCall, ToolResult, function_tool, run_tool_loop
from lab.clients.examples import TOOLS
from lab.clients.fake import ScriptedLLM


@function_tool(
    "to_fahrenheit",
    "Convert a temperature from degrees Celsius to degrees Fahrenheit.",
    {"celsius": {"type": "number", "description": "Temperature in degrees Celsius"}},
)
def to_fahrenheit(celsius: float) -> dict:
    return {"celsius": celsius, "fahrenheit": round(celsius * 9 / 5 + 32, 1)}


ALL_TOOLS = [*TOOLS, to_fahrenheit]


def happy_path() -> None:
    model = ScriptedLLM(
        [
            [ToolCall("c1", "weather", {"city": "Zurich"})],
            [ToolCall("c2", "to_fahrenheit", {"celsius": 19})],
            "Zurich has 19 °C, that is 66.2 °F, and the sky is clear.",
        ]
    )
    res = run_tool_loop(model, [Message.user("How warm is Zurich in Fahrenheit?")], ALL_TOOLS)
    print("trace:", res.tool_trace)
    print("answer:", res.final_text)
    # The model saw the real tool output: 19 °C from the weather tool, 66.2 °F from ours.
    second_request = model.requests[2]["messages"]
    result = second_request[-1].content[0]
    assert isinstance(result, ToolResult) and json.loads(result.content)["fahrenheit"] == 66.2
    # Every request carries the schemas of all tools, the new one included.
    assert "to_fahrenheit" in [t.name for t in model.requests[0]["tools"]]
    assert res.stopped_by == "end_turn"


def error_path() -> None:
    model = ScriptedLLM([[ToolCall("c1", "to_kelvin", {"celsius": 19})], "I cannot convert to K."])
    res = run_tool_loop(model, [Message.user("Zurich in Kelvin?")], ALL_TOOLS)
    result = model.requests[1]["messages"][-1].content[0]
    print("error result:", result.content, "| is_error =", result.is_error)
    assert result.is_error and res.stopped_by == "end_turn"


def guard() -> None:
    forever = [[ToolCall(f"c{i}", "weather", {"city": "Berlin"})] for i in range(10)]
    res = run_tool_loop(ScriptedLLM(forever), [Message.user("Berlin?")], ALL_TOOLS, max_steps=3)
    print("guard:", res.stopped_by, "after", len(res.responses), "steps")
    assert res.stopped_by == "max_steps" and len(res.responses) == 3


def main() -> None:
    happy_path()
    error_path()
    guard()


if __name__ == "__main__":
    main()
