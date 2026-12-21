"""Tests for lab.search and lab.clients.embeddings: BM25, two-tower, fusion, reranking, MCP."""

from __future__ import annotations

import io
import json
import sys

import numpy as np
import pytest

from lab.clients import Message, ScriptedLLM, run_tool_loop
from lab.clients.base import HttpRequest
from lab.clients.embeddings import GeminiEmbedder, OpenAIEmbedder
from lab.clients.recorder import RecordingTransport, ReplayTransport, pack_floats, unpack_floats
from lab.search import BM25, DenseIndex, McpClient, McpServer, TwoTower, rrf
from lab.search import examples as ex
from lab.search.files import GREP_LIMIT, grep
from lab.search.mcp import LEGACY, META, PROTOCOL, UNSUPPORTED_PROTOCOL_VERSION, serve_stdio
from lab.search.metrics import by_kind, recall_at_k
from lab.search.rerank import parse_ranking, rerank
from lab.search.text import tokenize

# --- lexical ------------------------------------------------------------------------------


def test_tokens_keep_codes_and_numbers_whole():
    assert tokenize("Error E-417: pressure below 1.2 bar.") == [
        "error",
        "e-417",
        "pressure",
        "below",
        "1.2",
        "bar",
    ]


def test_bm25_prefers_rare_terms_and_short_documents():
    index = BM25(["a", "b", "c"], ["pump pump pump noise", "pump E-417", "pump " * 30 + "E-417"])
    assert index.rank("E-417", 3)[0] == "b"  # rare term, short document
    assert index.scores("unknownword").sum() == 0
    s = index.scores("pump")
    assert s[2] < 2 * s[1]  # thirty occurrences count for less than twice one: saturation


def test_rrf_rewards_agreement():
    assert rrf([["x", "y"], ["y", "z"]])[0] == "y"
    assert rrf([["a"], ["b"]], top=1) == ["a"]


# --- dense --------------------------------------------------------------------------------


def test_dense_index_finds_the_nearest_vector():
    vectors = np.eye(3)
    index = DenseIndex(["a", "b", "c"], vectors)
    assert index.rank_vectors(np.array([[0.1, 0.9, 0.0]]), 2) == [["b", "a"]]


def test_infonce_gradient_matches_finite_differences():
    model = TwoTower(seed=1)
    from lab.search.twotower import features

    xq, xd = features(["warranty of the pump", "noise level"]), features(["warranty", "noise"])
    loss, gq, _ = model.loss_and_grads(xq, xd)
    i, j = int(np.argmax(np.abs(gq).sum(axis=1))), 3
    eps = 1e-3
    model.w_query[i, j] += eps
    up = model.loss_and_grads(xq, xd)[0]
    model.w_query[i, j] -= 2 * eps
    down = model.loss_and_grads(xq, xd)[0]
    assert (up - down) / (2 * eps) == pytest.approx(gq[i, j], rel=0.05, abs=1e-4)


def test_training_lowers_the_loss_and_helps_retrieval():
    trained = ex.two_tower()
    assert trained.losses[-1] < 0.5 * trained.losses[0]
    qs = ex.questions()
    before = recall_at_k(qs, ex.rank_dense_with(ex.two_tower(trained=False), "titled"))[0]
    after = recall_at_k(qs, ex.rank_dense("two-tower", "titled"))[0]
    assert after > before


# --- embeddings over HTTP -------------------------------------------------------------------


def test_embedding_requests_and_responses():
    openai = OpenAIEmbedder("text-embedding-3-small", None, dimensions=8)
    req = openai.build_request(["a", "b"], "query")
    assert req.body == {
        "model": "text-embedding-3-small",
        "input": ["a", "b"],
        "dimensions": 8,
        "encoding_format": "float",
    }
    data = {
        "data": [{"index": 1, "embedding": [0.0, 2.0]}, {"index": 0, "embedding": [3.0, 0.0]}],
        "usage": {"prompt_tokens": 4},
    }
    assert openai.parse_response(data) == ([[3.0, 0.0], [0.0, 2.0]], 4)

    gemini = GeminiEmbedder("gemini-embedding-001", None, dimensions=8)
    body = gemini.build_request(["q"], "query").body
    assert body["requests"][0]["embedContentConfig"] == {
        "taskType": "RETRIEVAL_QUERY",
        "outputDimensionality": 8,
    }
    assert (
        gemini.build_request(["d"], "document").body["requests"][0]["embedContentConfig"][
            "taskType"
        ]
        == "RETRIEVAL_DOCUMENT"
    )


def test_embed_normalizes_and_batches():
    seen = []

    def server(req: HttpRequest):
        seen.append(len(req.body["input"]))
        return {
            "data": [{"index": i, "embedding": [3.0, 4.0]} for i in range(len(req.body["input"]))]
        }, 0.0

    out = OpenAIEmbedder("text-embedding-3-small", server).embed(["x"] * 150)
    assert seen == [100, 50]
    assert np.allclose(np.linalg.norm(out.vectors, axis=1), 1.0)
    assert out.tokens > 0 and out.cost_usd > 0


def test_cassettes_pack_vectors_and_replay_them(tmp_path):
    vector = [float(x) / 7 for x in range(100)]
    packed = pack_floats({"a": [vector, [1.0, 2.0]]})
    assert set(packed["a"][0]) == {"f32_base64"} and packed["a"][1] == [1.0, 2.0]
    assert np.allclose(unpack_floats(packed)["a"][0], vector, atol=1e-6)

    path = tmp_path / "c.json"
    rec = RecordingTransport(lambda req: ({"v": vector}, 0.1), path, digest=True)
    rec(HttpRequest("u", {}, {"x": 1}))
    assert "f32_base64" in path.read_text()
    data, _ = ReplayTransport(path)(HttpRequest("u", {}, {"x": 1}))
    assert np.allclose(data["v"], vector, atol=1e-6)


# --- reranking -----------------------------------------------------------------------------


def test_parse_ranking_skips_junk():
    assert parse_ranking('```json\n{"ranking": [3, "1", 3, 9, "x"]}\n```', 4) == [2, 0]
    assert parse_ranking("no json", 4) == []


def test_rerank_keeps_every_candidate():
    llm = ScriptedLLM(['{"ranking": [2]}'])
    order, _ = rerank(llm, "q", ["a", "b", "c"], ["pa", "pb", "pc"], k=1)
    assert order == ["b", "a", "c"]


# --- the recorded scenarios ------------------------------------------------------------------


def test_every_technique_ranks_every_question():
    qs = ex.questions()
    for name, technique in ex.TECHNIQUES.items():
        rankings = technique()
        assert len(rankings) == len(qs), name
        found, n = recall_at_k(qs, rankings)
        assert n == len(qs) and 0 <= found <= n
        assert sum(k for k, _ in by_kind(qs, rankings).values()) == found


def test_reranking_only_reorders_its_candidates():
    for q, before, after in zip(
        ex.questions(), ex.rank_hybrid("context"), ex.reranked()[0], strict=True
    ):
        assert sorted(after) == sorted(before[: ex.RERANK_DEPTH]), q.id


def test_every_chunk_has_a_context():
    found, responses = ex.contexts()
    assert set(found) == {c.id for c in ex.customer().chunks}
    assert all(found.values()) and len(responses) == len(found)


def test_answers_replay_for_every_provider_and_mode():
    for provider in ex.PROVIDERS:
        for mode in ex.ANSWER_MODES:
            items = ex.run_answers(ex.answer_client(provider, mode), mode)
            assert len(items) == len(ex.answer_questions())
            if mode == "rag":
                assert all(len(a.responses) == 1 for a in items)


# --- MCP --------------------------------------------------------------------------------------


def _meta(version=PROTOCOL):
    return {"_meta": {META + "protocolVersion": version}}


def test_mcp_server_speaks_both_revisions():
    server = McpServer(ex.tools())
    found = server.handle(
        {"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": _meta()}
    )
    assert found["result"]["supportedVersions"] == [PROTOCOL]
    listed = server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": _meta()})
    assert listed["result"]["resultType"] == "complete"
    assert listed["result"]["tools"][0]["name"] == "search_documents"
    legacy = server.handle({"jsonrpc": "2.0", "id": 3, "method": "initialize", "params": {}})
    assert legacy["result"]["protocolVersion"] == LEGACY
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    old = server.handle(
        {"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": _meta("2024-01-01")}
    )
    assert old["error"]["code"] == UNSUPPORTED_PROTOCOL_VERSION
    assert old["error"]["data"]["supported"] == [PROTOCOL]
    unknown = server.handle(
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {**_meta(), "name": "nope"}}
    )
    assert unknown["error"]["code"] == -32602


def test_mcp_tool_errors_are_results_not_protocol_errors():
    def boom(query: str) -> str:
        raise ValueError("index offline")

    from lab.clients.tools import function_tool

    tool = function_tool("search_documents", "d", {"query": {"type": "string"}})(boom)
    out = McpServer([tool]).handle(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {**_meta(), "name": "search_documents", "arguments": {"query": "x"}},
        }
    )
    assert (
        out["result"]["isError"] is True and "index offline" in out["result"]["content"][0]["text"]
    )


def test_serve_stdio_writes_one_line_per_response():
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": _meta()}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "not json",
    ]
    out = io.StringIO()
    serve_stdio(McpServer(ex.tools()), io.StringIO("\n".join(lines) + "\n"), out)
    responses = [json.loads(line) for line in out.getvalue().splitlines()]
    assert [r.get("id") for r in responses] == [1, None]
    assert responses[1]["error"]["code"] == -32700


def test_the_tool_loop_runs_unchanged_through_an_mcp_server():
    """The recorded agent answers replay byte for byte when the tool comes over MCP."""
    with McpClient([sys.executable, "-m", "lab.search.server"]) as client:
        tools = client.function_tools()
        assert [t.tool for t in tools] == [t.tool for t in ex.tools()]
        via_mcp = ex.run_answers(ex.answer_client("anthropic", "agent"), "agent", tools)
        assert any(m["method"] == "tools/call" for m, _ in client.log)
    direct = ex.run_answers(ex.answer_client("anthropic", "agent"), "agent")
    assert [a.text for a in via_mcp] == [a.text for a in direct]


def test_scripted_model_can_use_the_search_tool():
    code = ex.customer().products[0].errors[0].code
    from lab.clients.base import ToolCall

    llm = ScriptedLLM([[ToolCall("1", "search_documents", {"query": code})], "Answer: done"])
    result = run_tool_loop(llm, [Message.user("?")], ex.tools())
    assert code in result.messages[2].content[0].content


# --- search without an index ------------------------------------------------------------------


def test_grep_returns_lines_with_document_and_line_number():
    product, error = ex.customer().products[0], ex.customer().products[0].errors[0]
    out = grep(ex.customer().documents, error.code)
    assert out.splitlines()[0].startswith(f"[manual-{product.sku}, line ")
    assert error.fault.title in out
    assert grep(ex.customer().documents, "no such phrase anywhere") == "No matching lines."


def test_grep_caps_its_output_and_survives_a_broken_expression():
    out = grep(ex.customer().documents, "firmware")
    assert len(out.splitlines()) == GREP_LIMIT + 1 and "more matching lines" in out
    assert grep(ex.customer().documents, "E-4[") == grep(ex.customer().documents, r"E-4\[")


def test_read_document_returns_the_text_the_answer_needs():
    grep_tool, read_tool = ex.grep_tools()
    doc = ex.customer().documents[0]
    assert read_tool.fn(document_id=doc.id) == doc.text
    assert "No document" in read_tool.fn(document_id="nope")
    assert doc.id in grep_tool.fn(pattern=doc.title.split(" · ")[0])


def test_answers_without_an_index_never_touch_the_search():
    for provider in ex.PROVIDERS:
        items = ex.run_answers(ex.answer_client(provider, "grep"), "grep")
        names = {c.name for a in items for r in a.responses for c in r.tool_calls}
        assert names <= {"grep_documents", "read_document"}
