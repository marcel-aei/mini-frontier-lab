"""Solution to exercise 01.6: the fourth dialect, a local OpenAI-compatible server.

vLLM, Ollama and llama.cpp all speak Chat Completions. Instead of starting a server we write a
small fake one as a transport: it reads the request body like a real server would and answers in
the Chat Completions format. ``LocalClient`` and the unchanged ``run_tool_loop`` do the rest.

    uv run python act-1-rented-intelligence/01-first-contact/solutions/ex05_local_server.py

To run it against a real server, replace ``fake_server`` with ``httpx_transport()`` and start
for example ``vllm serve Qwen/Qwen3-0.6B --enable-auto-tool-choice --tool-call-parser hermes``.
"""

from __future__ import annotations

import json

from lab.clients import Message, run_tool_loop
from lab.clients.base import HttpRequest
from lab.clients.examples import LAB_HANDBOOK, PROMPTS, TOOLS
from lab.clients.local import LocalClient

SEEN: list[dict] = []


def fake_server(req: HttpRequest) -> tuple[dict, float]:
    """A minimal Chat Completions server: two weather calls, a subtraction, then the answer."""
    body = req.body
    SEEN.append(body)
    results = [m for m in body["messages"] if m["role"] == "tool"]
    if not results:
        calls = [("weather", {"city": "Berlin"}), ("weather", {"city": "Munich"})]
    elif len(results) == 2:
        temps = [json.loads(r["content"])["temperature_c"] for r in results]
        calls = [("calculator", {"expression": f"{temps[1]} - {temps[0]}"})]
    else:
        diff = json.loads(results[-1]["content"])["result"]
        return _reply(content=f"Munich is {diff:g} °C warmer than Berlin.", body=body), 0.05
    tool_calls = [
        {
            "id": f"call_{len(results)}_{i}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }
        for i, (name, args) in enumerate(calls)
    ]
    return _reply(tool_calls=tool_calls, body=body), 0.05


def _reply(*, body: dict, content: str | None = None, tool_calls: list | None = None) -> dict:
    prompt = sum(len(json.dumps(m)) for m in body["messages"]) // 4
    return {
        "object": "chat.completion",
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content, "tool_calls": tool_calls},
                "finish_reason": "tool_calls" if tool_calls else "stop",
            }
        ],
        "usage": {"prompt_tokens": prompt, "completion_tokens": 20},
    }


def main() -> None:
    client = LocalClient("Qwen/Qwen3-0.6B", fake_server)
    res = run_tool_loop(client, [Message.user(PROMPTS["tool-loop"])], TOOLS, system=LAB_HANDBOOK)
    print("trace: ", res.tool_trace)
    print("answer:", res.final_text)
    print(
        "requests:",
        len(SEEN),
        "| prompt tokens per request:",
        [r.usage.prompt_tokens for r in res.responses],
    )
    # What the server saw: tools in the OpenAI function format, results as role "tool".
    assert SEEN[0]["tools"][0]["type"] == "function"
    assert [m["role"] for m in SEEN[1]["messages"]][-2:] == ["tool", "tool"]
    assert "4" in res.final_text and res.stopped_by == "end_turn"


if __name__ == "__main__":
    main()
