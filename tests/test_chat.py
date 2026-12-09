"""Tests for lab.chat and lab.clients.streaming: tree, generator, layout, strategies, streams."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from lab.chat import (
    ChatApp,
    Compaction,
    ConversationTree,
    MemoryNotes,
    MemoryStore,
    PromptLayout,
    StreamLog,
    Window,
    make_conversation,
    simulate_cache,
)
from lab.chat import examples as ex
from lab.chat.conversations import SLOTS, oracle_answer, oracle_facts, parse_answers
from lab.chat.layout import AnthropicChatClient, render
from lab.chat.memory import parse_memories
from lab.chat.resume import read_with_reconnects
from lab.clients import Message, ScriptedLLM
from lab.clients.base import HttpRequest
from lab.clients.recorder import CassetteMismatch, RecordingTransport, ReplayTransport
from lab.clients.streaming import StreamEnd, TextDelta, collect, stream

# --- tree ----------------------------------------------------------------------------------


def test_edit_keeps_the_old_branch():
    tree = ConversationTree()
    q1 = tree.append(Message.user("first"))
    tree.append(Message.assistant("answer 1"))
    q2 = tree.append(Message.user("second"))
    tree.append(Message.assistant("answer 2"))
    q2b = tree.edit(q2, Message.user("second, edited"))
    tree.append(Message.assistant("answer 2b"))

    assert tree.siblings(q2) == [q2, q2b]
    assert [m.text for m in tree.messages()] == ["first", "answer 1", "second, edited", "answer 2b"]
    tree.switch(q2)
    assert [m.text for m in tree.messages()][-1] == "answer 2"
    assert tree.path(tree.active)[0].id == q1
    assert len(tree.leaves()) == 2
    assert tree.stored_tokens() > tree.path_tokens()


def test_tree_round_trips_through_json():
    tree = ConversationTree()
    tree.append(Message.user("hi"), source="test")
    tree.append(Message.assistant("hello"))
    again = ConversationTree.from_json(tree.to_json())
    assert again.messages() == tree.messages()
    assert again.nodes["n1"].meta == {"source": "test"}
    assert again.append(Message.user("next")) == "n3"


# --- generator and ground truth ------------------------------------------------------------


def test_generator_is_deterministic_and_consistent():
    a, b = make_conversation(7), make_conversation(7)
    assert a == b and len(a.turns) == 100 and len(a.facts) == 8
    text = "\n".join(m.text for m in a.messages())
    for fact in a.facts:
        assert fact.first_turn <= fact.turn
        assert fact.value in a.turns[fact.turn][0]
        for old in fact.stale:
            assert old != fact.value
    assert oracle_facts(text) == {f.slot: f.value for f in a.facts}


def test_distractors_are_not_facts():
    slot = SLOTS["cat"]
    text = slot.distractor.format(v="Kiwi") + " " + slot.state.format(v="Otto")
    assert oracle_facts(text) == {"cat": "Otto"}
    assert oracle_facts(slot.distractor.format(v="Kiwi")) == {}


def test_scoring_reads_json_answers():
    conv = make_conversation(3)
    perfect = oracle_answer("\n".join(m.text for m in conv.messages()), conv.question_prompt())
    assert all(conv.score(f"```json\n{perfect}\n```"))
    assert not any(conv.score("I do not remember."))
    assert parse_answers('Sure: {"1": "Graz"} done') == {"1": "Graz"}


# --- context strategies --------------------------------------------------------------------


def _history(turns: int) -> list[Message]:
    return make_conversation(1, n_turns=turns).messages()


def test_window_respects_budget_and_starts_with_a_user_message():
    msgs = _history(60) + [Message.user("question")]
    budget = 800
    ctx = Window(budget).view(msgs)
    assert ctx.tokens <= budget
    assert ctx.messages[0].role == "user" and ctx.messages[-1].text == "question"


def test_compaction_is_memoized_and_shared_by_branches():
    llm = ScriptedLLM([f"summary {i}" for i in range(20)])
    strategy = Compaction(llm, budget=800)
    msgs = _history(60)
    first = strategy.view(msgs + [Message.user("a")])
    calls = len(llm.requests)
    assert calls >= 2 and first.notes.endswith(f"summary {calls - 1}")
    assert first.tokens <= 800
    strategy.view(msgs + [Message.user("b")])  # a sibling branch: same trunk, no new calls
    assert len(llm.requests) == calls
    # Each summary call receives the previous summary.
    assert "summary 0" in llm.requests[1]["messages"][0].text


def test_memory_strategy_keeps_facts_in_notes():
    reply = json.dumps({"memories": [{"key": "city", "value": "Graz"}]})
    llm = ScriptedLLM([reply] * 10)
    strategy = MemoryNotes(llm, budget=800)
    ctx = strategy.view(_history(60) + [Message.user("Where do I live?")])
    assert "- city: Graz" in ctx.notes
    store = strategy.flush(_history(60))
    assert store.items == {"city": "Graz"}


def test_parse_memories_skips_garbage():
    assert parse_memories("no json") == {}
    assert parse_memories('{"memories": [{"key": "a", "value": 1}, {"value": "x"}]}') == {"a": "1"}
    store = MemoryStore({"city": "Graz"})
    store.update({"city": "Linz"})
    assert store.render().endswith("- city: Linz")


# --- layout --------------------------------------------------------------------------------


def test_time_at_the_tail_keeps_the_prefix_stable():
    now = dt.datetime(2026, 12, 9, 9, 0, 0)
    tail = PromptLayout("rules " * 2000, time_position="tail")
    head = PromptLayout("rules " * 2000, time_position="head")
    assert tail.system(now=now) == tail.system(now=now + dt.timedelta(seconds=1))
    assert head.system(now=now) != head.system(now=now + dt.timedelta(seconds=1))
    assert tail.stamp("hi", now).endswith("[Current time: 2026-12-09 09:00:00]")

    def prompts(layout):
        history: list[Message] = []
        out = []
        for i in range(4):
            t = now + dt.timedelta(seconds=30 * i)
            history = history + [Message.user(layout.stamp(f"q{i}", t))]
            out.append(render(layout.system(now=t), history))
            history = history + [Message.assistant(f"a{i}")]
        return out

    assert all(c > 0 for c in simulate_cache(prompts(tail))[1:])
    assert simulate_cache(prompts(head)) == [0, 0, 0, 0]


def test_anthropic_chat_client_sets_two_breakpoints():
    client = AnthropicChatClient("claude-haiku-5-5", transport=None)
    req = client.build_request(
        [Message.user("a"), Message.assistant("b"), Message.user("c")],
        system="sys",
        tools=[],
        max_tokens=10,
    )
    assert req.body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert req.body["messages"][-1]["content"][-1]["cache_control"] == {"type": "ephemeral"}
    assert "cache_control" not in req.body["messages"][0]["content"][-1]


# --- recorder and streams ------------------------------------------------------------------


def test_digest_replay_detects_a_changed_body(tmp_path):
    path = tmp_path / "c.json"
    rec = RecordingTransport(lambda r: ({"ok": True}, 0.1), path, digest=True)
    rec(HttpRequest("https://x", {}, {"a": 1, "b": [1, 2]}))
    saved = json.loads(path.read_text())["interactions"][0]
    assert "request" not in saved and len(saved["request_sha256"]) == 64

    assert ReplayTransport(path)(HttpRequest("https://x", {}, {"b": [1, 2], "a": 1}))[0] == {
        "ok": True
    }
    with pytest.raises(CassetteMismatch, match="digest"):
        ReplayTransport(path)(HttpRequest("https://x", {}, {"a": 2, "b": [1, 2]}))


def test_recorder_omits_opaque_reasoning_blobs(tmp_path):
    blob = "gAAAAB" + "x" * 30 + "sk-" + "A" * 30
    reasoning = {"type": "reasoning", "summary": [], "encrypted_content": blob}
    response = {"output": [reasoning, {"type": "message", "content": []}]}
    path = tmp_path / "c.json"
    rec = RecordingTransport(lambda r: (response, 0.1), path, digest=True)
    assert rec(HttpRequest("https://x", {}, {}))[0] == response  # the caller sees it all
    events = [(0.0, json.dumps({"item": reasoning})), (0.1, "[DONE]")]
    rec.inner_stream = lambda r: iter(events)
    assert [d for _, d in rec.stream(HttpRequest("https://x", {}, {"s": 1}))] == [
        d for _, d in events
    ]
    text = path.read_text()
    assert blob not in text and text.count(f"<omitted: {len(blob)} chars>") == 2


@pytest.mark.parametrize("provider", ex.PROVIDERS)
def test_stream_replays_and_assembles_a_response(provider):
    result = ex.run_stream(ex.chat_client(provider, f"stream-{provider}"))
    assert not result.cancelled and result.response is not None
    assert (
        result.text == result.response.text and len(result.deltas) > 1
    )  # Gemini: few large chunks
    assert result.response.usage.output_tokens > 0
    ts = [d.t for d in result.deltas]
    assert ts == sorted(ts) and result.ttft_s == ts[0]


def test_cancel_closes_the_stream_early():
    client = ex.chat_client("anthropic", "stream-anthropic")
    events = stream(client, [Message.user(ex.STREAM_PROMPT)], system=ex.INSTRUCTIONS)
    result = collect(events, cancel_after=100)
    assert result.cancelled and result.response is None
    assert 100 <= len(result.text) < 300


def test_stream_log_resumes_after_reconnects():
    client = ex.chat_client("openai", "stream-openai")
    log = StreamLog()
    log.pump(stream(client, [Message.user(ex.STREAM_PROMPT)], system=ex.INSTRUCTIONS))
    assert log.status == "done"
    text, connections = read_with_reconnects(log, drops=[5, 7])
    assert text == log.text == log.response.text and connections == 3


def test_stream_log_cancel_keeps_partial_text():
    log = StreamLog()
    events = iter([TextDelta("a", 0.1), TextDelta("b", 0.2), TextDelta("c", 0.3)])
    log.pump(events, cancel_at=2)
    assert log.status == "cancelled" and log.text == "ab" and log.response is None


def test_stream_end_carries_cost():
    events = list(
        stream(
            ex.chat_client("gemini", "stream-gemini"),
            [Message.user(ex.STREAM_PROMPT)],
            system=ex.INSTRUCTIONS,
        )
    )
    assert isinstance(events[-1], StreamEnd) and events[-1].response.cost_usd > 0


# --- the app -------------------------------------------------------------------------------


def test_app_regenerate_adds_a_sibling_answer():
    app = ChatApp(ScriptedLLM(["one", "two", "three"]))
    app.send("q")
    first = app.tree.active
    app.regenerate()
    assert app.tree.siblings(first) == [first, app.tree.active]
    assert [m.text for m in app.tree.messages()] == ["q", "two"]
    app.send("again")
    assert len(app.tree.messages()) == 4 and app.cost_usd == 0.0


def test_errors_name_the_kind_of_mistake():
    conv = make_conversation(0)
    changed = next(i for i, f in enumerate(conv.facts) if f.stale and f.distractor)
    fact = conv.facts[changed]
    key = str(changed + 1)
    assert conv.errors(json.dumps({key: fact.stale[0]}))[changed] == "stale"
    assert conv.errors(json.dumps({key: fact.distractor}))[changed] == "distractor"
    assert conv.errors(json.dumps({key: "unknown"}))[changed] == "unknown"
    assert conv.errors(json.dumps({key: fact.value}))[changed] == "correct"


def test_layout_clock_starts_at_the_recording_time_and_replays_it(tmp_path):
    path = tmp_path / "layout.json"
    rec = RecordingTransport(lambda r: ({}, 0.0), path)
    start = ex.clock_start(ex.chat_client("openai", "unused", transport=rec))
    assert start != ex.LAYOUT_START and rec.meta["clock_start"] == start.isoformat()
    rec.save()
    replay = ex.chat_client("openai", "unused", transport=ReplayTransport(path))
    assert ex.clock_start(replay) == start
    assert ex.clock_start(ex.chat_client("openai", "unused", transport=lambda r: ({}, 0))) == (
        ex.LAYOUT_START
    )


@pytest.mark.parametrize("digest", [True, False])
def test_signatures_sent_back_replay_after_scrubbing(tmp_path, digest):
    signature = "EqQB" + "y" * 20 + "AIza" + "B" * 30
    first = {"content": [{"type": "thinking", "thinking": "", "signature": signature}]}
    path = tmp_path / "c.json"
    rec = RecordingTransport(lambda r: (first, 0.1), path, digest=digest)
    live = rec(HttpRequest("https://x", {}, {"messages": []}))[0]
    rec(HttpRequest("https://x", {}, {"messages": [live]}))  # the loop sends the signature back
    assert signature not in path.read_text()

    replay = ReplayTransport(path)
    replayed = replay(HttpRequest("https://x", {}, {"messages": []}))[0]
    assert replayed["content"][0]["signature"] == f"<omitted: {len(signature)} chars>"
    replay(HttpRequest("https://x", {}, {"messages": [replayed]}))  # no mismatch
