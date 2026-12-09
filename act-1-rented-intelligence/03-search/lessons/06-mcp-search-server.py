"""03.6 · The Search as an MCP Server.

The lab's search runs in its own process and speaks the Model Context Protocol, so any MCP host
can use it: Claude Code, an IDE, or the lab's own tool loop. Server and client are written from
scratch in ``lab.search.mcp``: JSON-RPC 2.0, one message per line over stdin and stdout.

This program starts the server as a subprocess, asks it what it supports, lists its tools, calls
the search once, and then answers two of the customer's questions with Claude through the
server. The answers replay the cassettes of lesson 03.5 byte for byte: whether a tool runs in the
same process or behind MCP makes no difference to the model, only to the deployment.

    uv run python act-1-rented-intelligence/03-search/lessons/06-mcp-search-server.py

The protocol revision is 2026-07-28, which is stateless: no handshake, the version travels in
``params._meta`` of every request, and ``server/discover`` tells a client what the server supports.
Hosts that still open with ``initialize`` (revision 2025-11-25) get an answer too.

To use the server from Claude Code, register it once and ask about the customer:

    claude mcp add customer-search -- uv run --directory "$PWD" python -m lab.search.server

Exercise: add a second tool, ``get_document``, that returns a whole document by its id, and check
it with the server's ``handle`` method and over stdio. Reference solution:
``solutions/ex06_second_tool.py``.
"""

from __future__ import annotations

import json
import sys

from lab.search import McpClient
from lab.search import examples as ex


def show(message: dict, limit: int = 160) -> str:
    text = json.dumps(message, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + " ..."


def main() -> None:
    with McpClient([sys.executable, "-m", "lab.search.server"]) as client:
        found = client.discover()
        print("server/discover:", found["_meta"]["io.modelcontextprotocol/serverInfo"])
        print("  versions:", found["supportedVersions"], "| capabilities:", found["capabilities"])

        tools = client.list_tools()
        print("\ntools/list:", [t.name for t in tools])
        print("  input schema:", json.dumps(tools[0].input_schema))

        code = ex.customer().products[0].errors[0].code
        result = client.call_tool("search_documents", {"query": f"error code {code}"})
        print(f"\ntools/call search_documents('error code {code}'):")
        print("  " + result.split("\n\n")[0].replace("\n", "\n  "))

        print("\nOn the wire, one line per message:")
        request, response = client.log[-1]
        print("  ->", show(request))
        print("  <-", show(response))

        print("\nClaude answers through the MCP server (recorded responses):")
        llm = ex.answer_client("anthropic", "agent")
        items = ex.run_answers(llm, "agent", client.function_tools())
        for item in [a for a in items if a.question.hops == 2][:2]:
            print(f"  {item.question.text}")
            print(f"    searches: {item.searches}")
            print(f"    answer: {item.answer} (expected {item.question.answer})")
        calls = sum(1 for m, _ in client.log if m["method"] == "tools/call")
        print(f"\n{calls} tools/call requests in total; the server needed no API key.")


if __name__ == "__main__":
    main()
