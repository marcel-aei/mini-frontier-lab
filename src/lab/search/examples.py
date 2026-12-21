"""The scenarios of chapter 03, shared by lessons, checkpoint, recorder and synthetic cassettes.

| Scenario | Cassettes | What it measures |
|---|---|---|
| ``run_contexts`` | ``03/context-anthropic`` | one context per chunk, written by a model |
| ``run_embeddings`` | ``03/embed-<texts>-<provider>`` | API embeddings of chunks and questions |
| ``run_rerank`` | ``03/rerank-anthropic`` | the top 20 of the hybrid search, reordered |
| ``run_answers`` | ``03/answer-<rag,agent,best,grep>-<provider>`` | answers from one search, from search as a tool (the lab's search, or the design doc's: ``03/embed-best-<provider>-gemini``), and from grep and reading without an index |

The customer is ``make_customer(0)``; the two-tower model trains on the ``train`` questions of
customers 1 to 4, so it never sees the test company or the wording of a test question.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import numpy as np

from lab.clients import CLIENTS, make_client
from lab.clients.base import HttpClient, Response, Transport
from lab.clients.embeddings import EMBEDDERS, EMBEDDING_MODELS, Embedder, Embeddings, make_embedder
from lab.clients.examples import PROVIDERS
from lab.clients.tools import FunctionTool
from lab.core.cost import DEFAULT_MODELS
from lab.core.mode import Mode, get_mode
from lab.customer import Customer, Question, make_customer
from lab.search.bm25 import BM25
from lab.search.contextual import contextualize, with_context
from lab.search.dense import DenseIndex
from lab.search.files import file_tools
from lab.search.fusion import rrf
from lab.search.rerank import rerank
from lab.search.tool import (
    Answered,
    EmbeddingSearcher,
    Searcher,
    answer_agent,
    answer_rag,
    search_tool,
)
from lab.search.twotower import TwoTower

__all__ = ["PROVIDERS"]

CUSTOMER_SEED = 0
TRAIN_SEEDS = (1, 2, 3, 4)
VARIANTS = ("plain", "titled", "context")
EMBED_PROVIDERS = tuple(EMBEDDING_MODELS)  # openai, gemini
DEPTH = 50  # candidates per retriever before fusion
RERANK_DEPTH = 20
K = 10


@cache
def customer() -> Customer:
    return make_customer(CUSTOMER_SEED)


@cache
def questions() -> tuple[Question, ...]:
    return tuple(customer().questions())


@cache
def two_tower(trained: bool = True) -> TwoTower:
    pairs = [p for seed in TRAIN_SEEDS for p in make_customer(seed).training_pairs()]
    model = TwoTower(seed=0)
    return model.fit(pairs) if trained else model


# --- clients ---------------------------------------------------------------------------------


def llm_client(
    provider: str, cassette: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> HttpClient:
    """The chat client every chapter 03 cassette is recorded with (request digests)."""
    if transport is not None:  # synthetic cassettes
        return CLIENTS[provider](DEFAULT_MODELS[provider], transport)
    return make_client(provider, cassette=f"03/{cassette}.json", mode=mode, digest=True)


def embedder(
    provider: str, texts: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> Embedder:
    """``texts`` is a chunk variant (plain, titled, context) or ``queries``."""
    if transport is not None:
        return EMBEDDERS[provider](EMBEDDING_MODELS[provider], transport)
    return make_embedder(provider, cassette=f"03/embed-{texts}-{provider}.json", mode=mode)


def replayed() -> Mode | None:
    """The mode of the cached results below. While a chapter is being recorded they replay what
    the recorder just wrote, so nothing is recorded twice; otherwise the configured mode."""
    return Mode.SAMPLE if get_mode() is Mode.RECORD else None


# --- contextual retrieval --------------------------------------------------------------------


def run_contexts(client: HttpClient) -> tuple[dict[str, str], list[Response]]:
    return contextualize(client, customer())


@cache
def contexts() -> tuple[dict[str, str], tuple[Response, ...]]:
    # The contexts are part of the index: built once, recorded, and always replayed.
    found, responses = run_contexts(llm_client("anthropic", "context-anthropic", mode=Mode.SAMPLE))
    return found, tuple(responses)


def chunk_texts(variant: str) -> list[str]:
    chunks = customer().chunks
    if variant == "plain":
        return [c.plain for c in chunks]
    if variant == "titled":
        return [c.titled for c in chunks]
    found = contexts()[0]
    return [with_context(c, found[c.id]) for c in chunks]


def chunk_ids() -> list[str]:
    return [c.id for c in customer().chunks]


# --- embeddings ------------------------------------------------------------------------------


def run_embeddings(client: Embedder, texts: str) -> Embeddings:
    if texts == "queries":
        return client.embed([q.text for q in questions()], side="query")
    return client.embed(chunk_texts(texts), side="document")


@cache
def embeddings(provider: str, texts: str) -> Embeddings:
    if provider == "two-tower":
        model = two_tower()
        if texts == "queries":
            vectors = model.encode_queries([q.text for q in questions()])
        else:
            vectors = model.encode_documents(chunk_texts(texts))
        return Embeddings(vectors, 0, "local")
    # Chunk embeddings are the index and always replayed; questions follow the configured mode.
    mode = replayed() if texts == "queries" else Mode.SAMPLE
    return run_embeddings(embedder(provider, texts, mode=mode), texts)


# --- rankings for the test questions ---------------------------------------------------------


@cache
def bm25(variant: str) -> BM25:
    return BM25(chunk_ids(), chunk_texts(variant))


@cache
def rank_bm25(variant: str) -> tuple[tuple[str, ...], ...]:
    index = bm25(variant)
    return tuple(tuple(index.rank(q.text, DEPTH)) for q in questions())


def rank_dense_with(model: TwoTower, variant: str) -> tuple[tuple[str, ...], ...]:
    """Rankings of a given two-tower model, for example an untrained one."""
    index = DenseIndex(chunk_ids(), model.encode_documents(chunk_texts(variant)))
    queries = model.encode_queries([q.text for q in questions()])
    return tuple(tuple(r) for r in index.rank_vectors(queries, DEPTH))


@cache
def rank_dense(provider: str, variant: str) -> tuple[tuple[str, ...], ...]:
    index = DenseIndex(chunk_ids(), embeddings(provider, variant).vectors)
    queries = embeddings(provider, "queries").vectors
    return tuple(tuple(r) for r in index.rank_vectors(queries, DEPTH))


@cache
def rank_hybrid(variant: str, dense: str = "openai") -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(rrf([a, b], top=DEPTH))
        for a, b in zip(rank_bm25(variant), rank_dense(dense, variant), strict=True)
    )


def run_rerank(client: HttpClient) -> tuple[list[list[str]], list[Response]]:
    """The top ``RERANK_DEPTH`` of the contextual hybrid search, reordered by a model."""
    texts = dict(zip(chunk_ids(), chunk_texts("context"), strict=True))
    rankings, responses = [], []
    for q, candidates in zip(questions(), rank_hybrid("context"), strict=True):
        ids = list(candidates[:RERANK_DEPTH])
        order, response = rerank(client, q.text, ids, [texts[i] for i in ids], k=K)
        rankings.append(order)
        responses.append(response)
    return rankings, responses


@cache
def reranked() -> tuple[tuple[tuple[str, ...], ...], tuple[Response, ...]]:
    rankings, responses = run_rerank(llm_client("anthropic", "rerank-anthropic", mode=replayed()))
    return tuple(tuple(r) for r in rankings), tuple(responses)


# The ablation of the checkpoint: one ranking per question for each technique.
TECHNIQUES: dict[str, Callable[[], tuple[tuple[str, ...], ...]]] = {
    "BM25": lambda: rank_bm25("plain"),
    "two-tower": lambda: rank_dense("two-tower", "plain"),
    "OpenAI embeddings": lambda: rank_dense("openai", "plain"),
    "Gemini embeddings": lambda: rank_dense("gemini", "plain"),
    "hybrid": lambda: rank_hybrid("plain"),
    "hybrid + title": lambda: rank_hybrid("titled"),
    "hybrid + context": lambda: rank_hybrid("context"),
    "hybrid + context + rerank": lambda: reranked()[0],
}


# --- search as a tool ------------------------------------------------------------------------


@cache
def searcher() -> Searcher:
    """The lab's search engine without API calls: BM25 and the two-tower model over chunks
    with their recorded context. The MCP server serves the same engine."""
    return Searcher(customer().chunks, chunk_texts("context"), two_tower())


def tools() -> list[FunctionTool]:
    return [search_tool(searcher())]


def best_tools(
    provider: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> list[FunctionTool]:
    """``search_documents`` over the pipeline of design doc 03: Gemini's embeddings of the chunks
    with their context. Each search embeds its query with Gemini; those calls are recorded per
    answering provider, in ``03/embed-best-<provider>-gemini``."""
    query_embedder = embedder("gemini", f"best-{provider}", mode=mode, transport=transport)
    vectors = embeddings("gemini", "context").vectors
    return [search_tool(EmbeddingSearcher(customer().chunks, vectors, query_embedder))]


def grep_tools() -> list[FunctionTool]:
    """No index: grep over the documents and reading a whole document (``lab.search.files``)."""
    return file_tools(customer().documents)


# one search, search as a tool (the lab's search; the design doc's), no index
ANSWER_MODES = ("rag", "agent", "best", "grep")
ANSWER_SINGLE = 4  # single-hop questions per kind
ANSWER_HOPS = 20


@cache
def answer_questions() -> tuple[Question, ...]:
    """Single-hop questions (``ANSWER_SINGLE`` of each kind of the test set), then two-hop."""
    single: list[Question] = []
    for kind in ("code", "symptom", "scoped", "paraphrase", "bulletin"):
        single += [q for q in questions() if q.kind == kind][:ANSWER_SINGLE]
    return tuple(single + customer().hop_questions(ANSWER_HOPS))


def run_answers(
    client: HttpClient, mode: str, tool_list: list[FunctionTool] | None = None
) -> list[Answered]:
    """Answer every question of ``answer_questions`` with one search (``rag``), with search
    as a tool (``agent``), or with grep and reading over the documents, without an index
    (``grep``). ``best`` is search as a tool over the pipeline of design doc 03."""
    company = customer().name
    if mode == "rag":
        return [answer_rag(client, q, searcher(), company) for q in answer_questions()]
    if tool_list is None and mode == "best":
        tool_list = best_tools(client.provider, mode=replayed())
    if tool_list is None:
        tool_list = grep_tools() if mode == "grep" else tools()
    return [answer_agent(client, q, tool_list, company) for q in answer_questions()]


def answer_client(provider: str, mode: str) -> HttpClient:
    return llm_client(provider, f"answer-{mode}-{provider}", mode=replayed())


def accuracy(items: list[Answered], hops: int) -> tuple[int, int]:
    chosen = [a.correct for a in items if a.question.hops == hops]
    return sum(chosen), len(chosen)


def gold_found(items: list[Answered]) -> list[bool]:
    """Per question: did any search or tool output show the model the section that answers it?"""
    chunk = customer().chunk
    return [any(chunk(a.question.gold[-1]).text in r for r in a.results) for a in items]


def mean(values) -> float:
    return float(np.mean(list(values))) if values else 0.0
