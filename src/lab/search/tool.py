"""Search as a tool: the model decides what to search for, and how often.

A fixed pipeline (retrieve, then answer) searches once, with the user's question. That fails
when the question needs a fact that only a first result reveals: "the unit that reports E-417"
names no product, so the product's warranty section cannot match. Given search as a tool, the
model looks up the code, reads the product's name, and searches again.

``Searcher`` is the lab's search engine without any API: BM25 and the two-tower model, fused with
RRF, over chunks with their context. ``EmbeddingSearcher`` is the search of design doc 03: an
embedding API over chunks with their context, one API call per query. ``search_tool`` wraps
either for ``run_tool_loop``; chapter 03's
MCP server serves the same tool to any MCP host.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from lab.clients.base import LLMClient, Message, Response, ToolResult
from lab.clients.embeddings import Embedder
from lab.clients.tools import FunctionTool, function_tool, run_tool_loop
from lab.customer import Chunk, Question, answer_matches
from lab.search.bm25 import BM25
from lab.search.dense import DenseIndex
from lab.search.fusion import rrf
from lab.search.twotower import TwoTower

SEARCH_DESCRIPTION = (
    "Search the company's manuals, service bulletins, policies, workflow descriptions and "
    "resolved support tickets. Returns the best matching sections with their document title. "
    "Search for one thing at a time, for example an error code, or a product name with the "
    "property you need."
)


class Searcher:
    """Hybrid search over a fixed set of chunks: BM25 and a two-tower model, fused with RRF."""

    def __init__(self, chunks: Sequence[Chunk], texts: Sequence[str], model: TwoTower):
        self.chunks = {c.id: c for c in chunks}
        ids = [c.id for c in chunks]
        self.bm25 = BM25(ids, texts)
        self.model = model
        self.dense = DenseIndex(ids, model.encode_documents(texts))

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        lexical = self.bm25.rank(query, 50)
        dense = self.dense.rank_vectors(self.model.encode_queries([query]), 50)[0]
        return [self.chunks[i] for i in rrf([lexical, dense], top=k)]


class EmbeddingSearcher:
    """Dense search over fixed chunk vectors; each query is embedded with an embedding API."""

    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray, embedder: Embedder):
        self.chunks = {c.id: c for c in chunks}
        self.dense = DenseIndex([c.id for c in chunks], vectors)
        self.embedder = embedder

    def search(self, query: str, k: int = 5) -> list[Chunk]:
        vector = self.embedder.embed([query], side="query").vectors
        return [self.chunks[i] for i in self.dense.rank_vectors(vector, k)[0]]


def format_results(chunks: Sequence[Chunk]) -> str:
    return "\n\n".join(f"[{c.doc_title} · {c.heading}]\n{c.text}" for c in chunks)


def search_tool(searcher: Searcher | EmbeddingSearcher, k: int = 5) -> FunctionTool:
    @function_tool(
        "search_documents",
        SEARCH_DESCRIPTION,
        {"query": {"type": "string", "description": "What to look for, in a few words"}},
    )
    def search_documents(query: str) -> str:
        found = searcher.search(query, k)
        return format_results(found) if found else "No results."

    return search_documents


INSTRUCTIONS = (
    "You answer questions of the support team of {company}. Use only the company's documents. "
    "If they do not contain the answer, say so. End your reply with one line of the form "
    "'Answer: <value>' that contains only the value, for example 'Answer: 24' or "
    "'Answer: E-417', or 'Answer: unknown'."
)
AGENT_HINT = " Search as often as you need; search for one thing at a time."


@dataclass
class Answered:
    question: Question
    responses: list[Response] = field(default_factory=list)
    searches: list[str] = field(default_factory=list)  # the argument of every tool call
    results: list[str] = field(default_factory=list)  # what the model read: results, tool outputs

    @property
    def text(self) -> str:
        return self.responses[-1].text if self.responses else ""

    @property
    def answer(self) -> str:
        """The value after the last 'Answer:', or the whole reply if there is none."""
        found = re.findall(r"answer:\s*(.+)", self.text, flags=re.I)
        return found[-1].strip() if found else self.text

    @property
    def correct(self) -> bool:
        return answer_matches(self.answer, self.question.answer)

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.responses)


def answer_rag(
    client: LLMClient, question: Question, searcher: Searcher, company: str, k: int = 5
) -> Answered:
    """Retrieve once with the question, then answer from the results."""
    results = format_results(searcher.search(question.text, k))
    prompt = f"Search results:\n\n{results}\n\nQuestion: {question.text}"
    response = client.complete(
        [Message.user(prompt)], system=INSTRUCTIONS.format(company=company), max_tokens=1024
    )
    return Answered(question, [response], [question.text], [results])


def answer_agent(
    client: LLMClient,
    question: Question,
    tools: Sequence[FunctionTool],
    company: str,
    max_steps: int = 6,
) -> Answered:
    """Let the model call the tools until it answers, at most ``max_steps`` requests. Any tools
    work: ``search_documents``, or ``grep_documents`` and ``read_document`` (``lab.search.files``)."""
    result = run_tool_loop(
        client,
        [Message.user(question.text)],
        tools,
        system=INSTRUCTIONS.format(company=company) + AGENT_HINT,
        max_steps=max_steps,
        max_tokens=1024,
    )
    searches = [str(next(iter(args.values()), "")) for _, args in result.tool_trace]
    # After the step limit the last tool outputs were never sent to the model: leave them out.
    seen = result.messages[:-1] if result.stopped_by == "max_steps" else result.messages
    outputs = [b.content for m in seen for b in m.content if isinstance(b, ToolResult)]
    return Answered(question, result.responses, searches, outputs)
