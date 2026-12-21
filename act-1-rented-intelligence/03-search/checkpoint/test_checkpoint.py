"""Checkpoint chapter 03: Search.

Goal 1: On 220 questions with known answers, the pipeline of the design doc (Gemini embeddings
        over chunks with context) finds the answering chunk in the top 10 for at least 85
        percent, beats BM25 by more than both intervals, and is not improved by fusing BM25 in.
Goal 2: Each technique earns its place where it should: BM25 on error codes, embeddings on
        paraphrases, context on sections that do not name their product, training on the
        two-tower model.
Goal 3: Search as a tool answers questions that need two searches better than one search does.
Goal 4: The search runs as an MCP server, and the ground truth and cassettes are clean.

Run: ``make checkpoint CHAPTER=03``
"""

import re
import sys
from functools import cache

import pytest

from lab.core.config import FIXTURES_DIR
from lab.core.stats import wilson
from lab.search import McpClient
from lab.search import examples as ex
from lab.search.metrics import by_kind, recall_at_k

pytestmark = pytest.mark.checkpoint

# Thresholds (see checkpoint/README.md).
MIN_RECALL = 0.85  # recall@10 of the chosen pipeline
MIN_CODE_RECALL_BM25 = 0.9
MIN_EMBEDDING_GAIN_PARAPHRASE = 0.15  # API embeddings over BM25 on paraphrased questions
MIN_CONTEXT_GAIN = 0.3  # hybrid with context over plain hybrid, on scoped and bulletin questions
MIN_TRAINING_GAIN = 0.15  # trained two-tower over the untrained one, titled chunks
MIN_TOOL_GAIN_TWO_HOP = 0.15  # search as a tool over one search, two-hop, three providers pooled


@cache
def recall(technique: str, kinds: tuple[str, ...] = ()) -> tuple[int, int]:
    rankings = ex.TECHNIQUES[technique]()
    if not kinds:
        return recall_at_k(ex.questions(), rankings)
    counts = by_kind(ex.questions(), rankings)
    return sum(counts[k][0] for k in kinds), sum(counts[k][1] for k in kinds)


def rate(k: int, n: int) -> float:
    return k / n


def chosen() -> tuple[int, int]:
    """The pipeline of design doc 03: Gemini embeddings over chunks with context."""
    return recall_at_k(ex.questions(), ex.rank_dense("gemini", "context"))


def test_chosen_pipeline_finds_the_answer():
    found, n = chosen()
    assert n == 220
    assert rate(found, n) >= MIN_RECALL, f"{found}/{n}"


def test_chosen_pipeline_beats_bm25_beyond_the_intervals():
    best_low, _ = wilson(*chosen())
    _, bm25_high = wilson(*recall("BM25"))
    assert best_low > bm25_high, f"{best_low:.2f} <= {bm25_high:.2f}"


def test_fusion_with_bm25_does_not_beat_the_chosen_pipeline():
    fused = recall_at_k(ex.questions(), ex.rank_hybrid("context", dense="gemini"))
    assert fused[0] <= chosen()[0], f"fused {fused[0]} > chosen {chosen()[0]}"


def test_bm25_finds_error_codes():
    assert rate(*recall("BM25", ("code",))) >= MIN_CODE_RECALL_BM25


@pytest.mark.parametrize("technique", ["OpenAI embeddings", "Gemini embeddings"])
def test_embeddings_bridge_paraphrases(technique):
    gain = rate(*recall(technique, ("paraphrase",))) - rate(*recall("BM25", ("paraphrase",)))
    assert gain >= MIN_EMBEDDING_GAIN_PARAPHRASE, f"{gain:.2f}"


def test_context_finds_sections_without_their_product():
    kinds = ("scoped", "bulletin")
    gain = rate(*recall("hybrid + context", kinds)) - rate(*recall("hybrid", kinds))
    assert gain >= MIN_CONTEXT_GAIN, f"{gain:.2f}"


def test_contrastive_training_helps():
    qs = ex.questions()
    before = rate(*recall_at_k(qs, ex.rank_dense_with(ex.two_tower(trained=False), "titled")))
    after = rate(*recall_at_k(qs, ex.rank_dense("two-tower", "titled")))
    assert after - before >= MIN_TRAINING_GAIN, f"{before:.2f} -> {after:.2f}"


def test_reranking_reorders_only_its_candidates():
    for before, after in zip(ex.rank_hybrid("context"), ex.reranked()[0], strict=True):
        assert sorted(after) == sorted(before[: ex.RERANK_DEPTH])


def test_search_as_a_tool_answers_two_hop_questions():
    pooled = {"rag": [0, 0], "agent": [0, 0]}
    for provider in ex.PROVIDERS:
        for mode in pooled:
            k, n = ex.accuracy(ex.run_answers(ex.answer_client(provider, mode), mode), hops=2)
            pooled[mode][0] += k
            pooled[mode][1] += n
    gain = rate(*pooled["agent"]) - rate(*pooled["rag"])
    assert gain >= MIN_TOOL_GAIN_TWO_HOP, f"agent {pooled['agent']}, rag {pooled['rag']}"


def test_search_runs_as_an_mcp_server():
    product, error = ex.customer().products[0], ex.customer().products[0].errors[0]
    with McpClient([sys.executable, "-m", "lab.search.server"]) as client:
        assert client.discover()["supportedVersions"] == ["2026-07-28"]
        assert [t.name for t in client.list_tools()] == ["search_documents"]
        text = client.call_tool("search_documents", {"query": f"error code {error.code}"})
    assert f"{product.name} · Installation and operating manual · Error {error.code}" in text


def test_ground_truth_is_consistent():
    qs = ex.questions()
    assert len({q.id for q in qs}) == len(qs) == 220
    chunks = {c.id for c in ex.customer().chunks}
    assert all(set(q.gold) <= chunks for q in [*qs, *ex.answer_questions()])
    assert ex.questions() == tuple(ex.customer().questions())  # seeded


def test_every_scenario_was_recorded():
    names = {p.stem for p in (FIXTURES_DIR / "03").glob("*.json")}
    expected = {"context-anthropic", "rerank-anthropic"}
    expected |= {f"embed-{t}-{p}" for p in ex.EMBED_PROVIDERS for t in (*ex.VARIANTS, "queries")}
    expected |= {f"answer-{m}-{p}" for p in ex.PROVIDERS for m in ex.ANSWER_MODES}
    expected |= {f"embed-best-{p}-gemini" for p in ex.PROVIDERS}
    assert expected <= names


def test_cassettes_contain_no_secrets():
    pattern = re.compile(r"(sk-[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|x-api-key)")
    hits = [
        path.name
        for path in (FIXTURES_DIR / "03").glob("*.json")
        if pattern.search(path.read_text("utf-8"))
    ]
    assert hits == []
