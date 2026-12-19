"""03.10 · Build session: search over the customer's documents.

The branch ``stage/03-search`` builds ``lab.customer`` and ``lab.search`` in seven commits. Check
it out with ``make stage CHAPTER=03``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the generator's text material, the scenarios and
   the cassettes (vectors packed as float32 by the recorder). Red tests.
2. The customer: a seeded company with products, documents, chats, workflows and ground truth.
3. Lexical search: tokens, BM25 and recall@k.
4. Embeddings: the OpenAI and Gemini endpoints, cosine search, and the two-tower model trained
   with InfoNCE.
5. Context, fusion and reranking: titles and model-written contexts, RRF, a listwise reranker.
6. Search as a tool: the lab's search engine in the tool loop, one search against many, the same
   tool over the chosen embeddings, and grep and reading over the documents without an index.
7. The MCP server and client over stdio. The checkpoint is green.

This script is the acceptance run at the end: the ablation of the checkpoint, the answers with and
without the tool, and one search through the MCP server.

    uv run python act-1-rented-intelligence/03-search/lessons/10-build-search.py

Without a key it replays ``data/fixtures/03``. Recording the chapter costs under one dollar; it
runs in the workflow *Record fixtures* (chapter 03).

Exercise: index a new kind of document, a frequently asked questions page, and show with a new
question that the search finds it. Reference solution: ``solutions/ex10_new_document.py``.
"""

from __future__ import annotations

import sys

from lab.core.config import get_settings
from lab.core.stats import share
from lab.search import McpClient
from lab.search import examples as ex
from lab.search.metrics import recall_at_k


def show_ablation() -> None:
    customer = ex.customer()
    print(f"Customer: {customer.name} (synthetic), {len(customer.chunks)} chunks\n")
    print("Step 1: recall@10 on 220 questions with known answers\n")
    for name, technique in ex.TECHNIQUES.items():
        print(f"  {name:<27}{share(*recall_at_k(ex.questions(), technique()))}")
    print()


def show_answers() -> None:
    print("Step 2: correct answers: one search (rag), tool (agent, best), no index (grep)\n")
    for provider in ex.PROVIDERS:
        for mode in ex.ANSWER_MODES:
            items = ex.run_answers(ex.answer_client(provider, mode), mode)
            single, double = ex.accuracy(items, 1), ex.accuracy(items, 2)
            print(
                f"  {provider:<10}{mode:<6} single-hop {share(*single):<22}two-hop {share(*double)}"
            )
    print()


def show_mcp() -> None:
    print("Step 3: the same search behind MCP\n")
    with McpClient([sys.executable, "-m", "lab.search.server"]) as client:
        print("  versions:", client.discover()["supportedVersions"])
        print("  tools:", [t.name for t in client.list_tools()])
        first = client.call_tool("search_documents", {"query": "express delivery surcharge"})
        print("  first result:", first.split("\n")[0])


def main() -> None:
    print(f"Mode: {get_settings().mode.value}\n")
    show_ablation()
    show_answers()
    show_mcp()


if __name__ == "__main__":
    main()
