"""Solution to exercise 03.6: a second tool, ``get_document``, on the MCP server.

Search returns sections. When a section is not enough (a workflow with several steps, a
bulletin whose action refers to its problem), the model can fetch the whole document by the id
that the search results now carry. The new tool is one more ``FunctionTool``; the server code
does not change, because ``tools/list`` and ``tools/call`` work for any list of tools.

The script checks the tool twice: with ``McpServer.handle``, a pure function of one message, and
over stdio, with this file started as a server in a subprocess (``--serve``).

    uv run python act-1-rented-intelligence/03-search/solutions/ex06_second_tool.py
"""

from __future__ import annotations

import sys

from lab.clients.tools import FunctionTool, function_tool
from lab.search import McpClient
from lab.search import examples as ex
from lab.search.mcp import META, PROTOCOL, McpServer, serve_stdio
from lab.search.server import INSTRUCTIONS
from lab.search.tool import search_tool


def document_tool() -> FunctionTool:
    customer = ex.customer()

    @function_tool(
        "get_document",
        "Return a whole document of the company by its id, for example 'manual-HP16-AUR' or "
        "'policy-rma'. Use it when a search result is a part of a longer procedure.",
        {"doc_id": {"type": "string", "description": "The id shown in brackets in a result"}},
    )
    def get_document(doc_id: str) -> str:
        ids = {d.id for d in customer.documents}
        if doc_id not in ids:
            raise KeyError(f"No document {doc_id!r}; use an id from a search result")
        doc = customer.document(doc_id)
        return f"{doc.title}\n\n{doc.text}"

    return get_document


def search_with_ids() -> FunctionTool:
    """The search tool, with the document id in every result so that it can be fetched."""
    tool = search_tool(ex.searcher())
    inner = tool.fn

    def search_documents(query: str) -> str:
        found = ex.searcher().search(query, 5)
        if not found:
            return inner(query)
        return "\n\n".join(f"[{c.doc_id} · {c.doc_title} · {c.heading}]\n{c.text}" for c in found)

    return FunctionTool(tool.tool, search_documents)


def build() -> McpServer:
    tools = [search_with_ids(), document_tool()]
    return McpServer(tools, name="customer-search", instructions=INSTRUCTIONS)


def call(server: McpServer, name: str, arguments: dict) -> dict:
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": arguments,
            "_meta": {META + "protocolVersion": PROTOCOL},
        },
    }
    return server.handle(message)["result"]


def main() -> None:
    server = build()
    workflow = next(d for d in ex.customer().documents if d.kind == "workflow")
    result = call(server, "get_document", {"doc_id": workflow.id})
    text = result["content"][0]["text"]
    print("handle, get_document:", text.splitlines()[0], f"({len(text)} characters)")
    assert not result["isError"] and workflow.title in text
    missing = call(server, "get_document", {"doc_id": "no-such-document"})
    print("handle, unknown id:", missing["content"][0]["text"][:80], missing["isError"])
    assert missing["isError"]

    with McpClient([sys.executable, __file__, "--serve"]) as client:
        names = [t.name for t in client.list_tools()]
        print("stdio, tools/list:", names)
        hit = client.call_tool("search_documents", {"query": workflow.title})
        doc_id = hit.split("]")[0].lstrip("[").split(" · ")[0]
        print("stdio, first search result is in document", doc_id)
        fetched = client.call_tool("get_document", {"doc_id": doc_id})
        print("stdio, get_document:", fetched.splitlines()[0])
        assert names == ["search_documents", "get_document"]
        assert fetched == call(server, "get_document", {"doc_id": doc_id})["content"][0]["text"]


if __name__ == "__main__":
    if "--serve" in sys.argv:
        serve_stdio(build())
    else:
        main()
