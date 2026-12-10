"""Tests for the safeguards of long recordings: the guard, the resuming recorder and resumable
stores. No network: every transport here is a function."""

from __future__ import annotations

import json

import pytest

from lab.clients import AnthropicClient, Message, ScriptedLLM, ToolCall
from lab.clients.base import HttpRequest
from lab.clients.guard import Guard, GuardTripped, guarded
from lab.clients.recorder import ResumingRecorder
from lab.customer import make_customer
from lab.evals.env import rollout
from lab.handover import examples as ex
from lab.handover.rules import rules
from lab.handover.store import Store
from lab.handover.traffic import handover_task

MODEL = "claude-haiku-5-5"


def answer(text: str = "ok", stop: str = "end_turn", out: int = 100) -> dict:
    return {"id": "m", "type": "message", "role": "assistant", "model": MODEL,
            "content": [{"type": "text", "text": text}], "stop_reason": stop,
            "usage": {"input_tokens": 1000, "output_tokens": out}}  # fmt: skip


def request(i: int = 0) -> HttpRequest:
    return HttpRequest("https://api.anthropic.com/v1/messages", {}, {"n": i})


def test_the_guard_stops_at_the_budget_and_then_everywhere():
    guard = Guard(budget_usd=0.0002)
    send = guard.wrap(lambda req: (answer(), 0.0), "anthropic", MODEL)
    send(request())  # about 0.00015 USD at the price in lab.core.cost
    send(request())  # crosses the budget: paid for, so it is returned and recorded
    assert "budget" in guard.reason
    with pytest.raises(GuardTripped):
        send(request())
    other = guard.wrap(lambda req: (answer(), 0.0), "anthropic", MODEL)
    with pytest.raises(GuardTripped):  # every transport of the recording stops
        other(request())


def test_the_guard_stops_when_answers_are_cut_off():
    guard = Guard(budget_usd=100, min_responses=10, max_truncated=0.05)
    stops = iter(["end_turn"] * 8 + ["max_tokens"] * 2)
    send = guard.wrap(lambda req: (answer(stop=next(stops)), 0.0), "anthropic", MODEL)
    for i in range(10):
        send(request(i))
    assert "max_tokens" in guard.reason
    assert "STOPPED" in guard.summary()


def test_a_client_error_stops_at_once_a_server_error_after_repeats():
    guard = Guard(budget_usd=100, pause_s=0)

    def bad(req):
        raise RuntimeError("HTTP 400 from https://api.anthropic.com/v1/messages: bad field")

    with pytest.raises(GuardTripped):
        guard.wrap(bad, "anthropic", MODEL)(request())
    assert "HTTP 400" in guard.reason

    guard = Guard(budget_usd=100, pause_s=0, max_errors=3)
    calls = []

    def flaky(req):
        calls.append(req)
        if len(calls) == 1:
            raise RuntimeError("HTTP 529 from x: overloaded")
        return answer(), 0.0

    guard.wrap(flaky, "anthropic", MODEL)(request())  # one more round after the pause
    assert not guard.reason and len(calls) == 2


def test_a_job_that_raises_stops_the_others():
    guard = Guard(budget_usd=100)

    def job():
        raise KeyError("parse")

    with pytest.raises(KeyError):
        guarded(job, guard)()
    assert "KeyError" in guard.reason


def test_the_recorder_continues_after_the_last_finished_episode(tmp_path):
    path = tmp_path / "suite.json"
    sent = []

    def live(req):
        sent.append(req.body["messages"][0]["content"])
        return answer(f"answer {len(sent)}"), 0.0

    def episode(transport, i):
        return AnthropicClient(MODEL, transport).complete([Message.user(f"task {i}")])

    meta = {"synthetic": False}
    first = ResumingRecorder(live, path, meta=meta, digest=True)
    for i in range(2):
        episode(first, i)
        first.mark_episode()
    episode(first, 2)  # the recording stops in the middle of episode 2
    assert json.loads(path.read_text())["meta"]["complete"] is False
    sent.clear()

    second = ResumingRecorder(live, path, meta=meta, digest=True)
    for i in range(4):
        episode(second, i)
        second.mark_episode()
    second.finish()
    assert second.replayed == 2  # episodes 0 and 1 come from the file
    assert len(sent) == 2  # episode 2 again from its start, and episode 3
    data = json.loads(path.read_text())
    assert data["meta"]["complete"] is True and "episodes" not in data["meta"]
    assert len(data["interactions"]) == 4

    third = ResumingRecorder(live, path, meta=meta, digest=True)  # finished: left alone
    assert third.done
    fresh = ResumingRecorder(live, path, meta=meta, digest=True, fresh=True)  # recorded again
    assert not fresh.done and fresh.interactions == []


def test_a_synthetic_cassette_is_replaced_not_continued(tmp_path):
    path = tmp_path / "suite.json"
    path.write_text(json.dumps({"meta": {"synthetic": True, "complete": False},
                                "interactions": [{"x": 1}]}))  # fmt: skip
    assert ResumingRecorder(lambda r: (answer(), 0.0), path).interactions == []


def test_a_store_continues_with_the_tasks_it_has_not_seen(tmp_path, monkeypatch):
    monkeypatch.setenv("LAB_FIXTURES_DIR", str(tmp_path))
    monkeypatch.setattr(ex, "SAVE_EVERY", 2)
    customer = make_customer(0)
    tasks = [handover_task(customer, "escalation", i) for i in range(5)]
    ran = []

    def go(task, fail_at=None):
        if task.id == fail_at:
            raise RuntimeError("provider gone")
        ran.append(task.id)
        t = task.tickets[0].ticket
        llm = ScriptedLLM([[ToolCall("1", "add_note", {"ticket": t, "text": "x"})], "done"])
        return rollout(llm, task, customer, rules=rules(customer)), []

    meta = {"synthetic": False}
    store = ex.resumable("pilot-test", meta)
    with pytest.raises(RuntimeError):
        ex.record_tasks(store, tasks, lambda t: go(t, tasks[3].id), lambda *_: False, 1)
    saved = Store.load(tmp_path / "06" / "pilot-test.json")
    assert [r["task"] for r in saved.outcomes] == [t.id for t in tasks[:3]]  # all that finished
    assert saved.meta["complete"] is False

    ran.clear()
    again = ex.resumable("pilot-test", meta)
    ex.record_tasks(again, tasks, go, lambda *_: False, 1)
    assert ran == [t.id for t in tasks[3:]]
    done = Store.load(tmp_path / "06" / "pilot-test.json")
    assert [r["task"] for r in done.outcomes] == [t.id for t in tasks]
    assert done.meta["complete"] is True
    assert len(ex.resumable("pilot-test", meta).outcomes) == 5  # finished: kept, nothing to run
    assert ex.resumable("pilot-test", meta, fresh=True).outcomes == []  # recorded again


def test_a_changed_request_format_records_again_a_later_difference_raises(tmp_path):
    from lab.clients.recorder import CassetteMismatch

    path = tmp_path / "suite.json"

    def episode(transport, i, limit=1024):
        client = AnthropicClient(MODEL, transport)
        return client.complete([Message.user(f"task {i}")], max_tokens=limit)

    live = lambda req: (answer(), 0.0)  # noqa: E731
    first = ResumingRecorder(live, path, meta={"synthetic": False}, digest=True)
    for i in range(2):
        episode(first, i)
        first.mark_episode()  # stopped before finish

    again = ResumingRecorder(live, path, meta={"synthetic": False}, digest=True)
    for i in range(2):
        episode(again, i, limit=4096)  # the first request differs: recorded again
        again.mark_episode()
    assert again.replayed == 0 and len(again.interactions) == 2

    third = ResumingRecorder(live, path, meta={"synthetic": False}, digest=True)
    episode(third, 0, limit=4096)  # replays
    assert third.replayed == 1
    with pytest.raises(CassetteMismatch):
        episode(third, 7, limit=4096)  # differs half-way: not repeatable
