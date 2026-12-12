"""The customer's document search as an MCP server over stdio.

    uv run python -m lab.search.server

Any MCP host can start it, for example Claude Code:

    claude mcp add customer-search -- uv run --directory /path/to/mini-frontier-lab python -m lab.search.server

The index is built at start from the recorded contexts (``data/fixtures/03``) and the two-tower
model, which trains in a few seconds; the server needs no API key. Logs go to stderr, because
stdout belongs to the protocol.
"""

from __future__ import annotations

import sys

from lab.search.mcp import McpServer, serve_stdio

INSTRUCTIONS = (
    "Search the documents of the customer: product manuals, service bulletins, policies, "
    "workflows and resolved support tickets. Search for one thing at a time."
)


def build() -> McpServer:
    from lab.search import examples as ex

    return McpServer(ex.tools(), name="customer-search", instructions=INSTRUCTIONS)


def main() -> None:
    server = build()
    print(f"customer-search ready: {len(server.tools)} tool(s)", file=sys.stderr, flush=True)
    serve_stdio(server)


if __name__ == "__main__":
    main()
