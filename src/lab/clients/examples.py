"""Shared example tools and scenarios for chapter 01.

Lessons, the build session and the boss quest all use the same tools, so the numbers match
everywhere.
"""

from __future__ import annotations

import ast
import operator

from lab.clients.tools import function_tool

WEATHER = {
    "berlin": {"temperature_c": 17, "sky": "cloudy"},
    "munich": {"temperature_c": 21, "sky": "sunny"},
    "hamburg": {"temperature_c": 14, "sky": "rain"},
    "zurich": {"temperature_c": 19, "sky": "clear"},
}


@function_tool(
    "weather",
    "Current weather for a city in Germany, Austria or Switzerland. Returns temperature in degrees Celsius and sky.",
    {"city": {"type": "string", "description": "City name, e.g. Berlin"}},
)
def weather(city: str) -> dict:
    key = city.strip().lower()
    if key not in WEATHER:
        raise KeyError(f"No data for {city}. Available: {', '.join(sorted(WEATHER))}")
    return {"city": city, **WEATHER[key]}


_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("Only numbers and + - * / ** are allowed")


@function_tool(
    "calculator",
    "Evaluates an arithmetic expression exactly, e.g. '21 - 17' or '2**10'.",
    {"expression": {"type": "string", "description": "Arithmetic expression"}},
)
def calculator(expression: str) -> dict:
    """A safe calculator: parses the expression instead of calling ``eval``."""
    value = _eval(ast.parse(expression, mode="eval").body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return {"expression": expression, "result": value}


TOOLS = [weather, calculator]

LAB_HANDBOOK = """You are the assistant of the Mini Frontier Lab. You answer concisely and precisely.

Rules for tools:
1. Use the weather tool for every question about weather or temperature. Never make up weather data.
2. Use the calculator tool for every calculation, even simple ones. Never do arithmetic in your head.
3. If you need several independent values, call the tools in parallel in one step.
4. If a tool reports an error, explain the error in one sentence and do not guess.
5. In your answer, state the numbers you got from tools, with units.

Style:
- At most three sentences, unless the user asks for more.
- No openers like "Great question". Start with the answer.
- Numbers with units, temperatures in degrees Celsius.
""" + "\n".join(
    f"Background {i}: The lab documents every decision with a measurement, its cost and its latency, "
    "so later chapters can build on it. Cost is reported per request in USD."
    for i in range(1, 31)
)

PROMPTS = {
    "hello": "Explain in one sentence what a token is.",
    "tool-loop": "How warm is it in Berlin and in Munich right now, and how big is the difference?",
    "tool-error": "What is 7 divided by 0?",
}

PROVIDERS = ("anthropic", "openai", "gemini")


def chapter01_client(provider: str, scenario: str, **kwargs):
    """The client all chapter 01 cassettes were recorded with.

    Anthropic caches the system prompt explicitly (breakpoint), OpenAI and Gemini cache implicitly.
    """
    from lab.clients import make_client

    if provider == "anthropic":
        kwargs.setdefault("cache_system", True)
    return make_client(provider, cassette=f"01/{scenario}-{provider}.json", **kwargs)
