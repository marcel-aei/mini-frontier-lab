"""Tests for lab.handover: the requirement, the signed rules, the tasks, the gate, the pilot,
the flywheel, the store and the report."""

from __future__ import annotations

import json
from math import isclose

import pytest

from lab.clients import ScriptedLLM, ToolCall
from lab.customer import make_customer
from lab.evals.env import CASES, Env, rollout
from lab.evals.policies import play
from lab.handover.flywheel import items, new_cases
from lab.handover.gate import Plan, decide, gate_result, modes, route
from lab.handover.pilot import TEAM_ERROR, compare, tally
from lab.handover.report import agent_env, read_env, report
from lab.handover.requirement import (
    expected_runs,
    go_probability,
    runs_needed,
    suite_bounds,
    true_rate_for,
    upper_bound,
)
from lab.handover.rules import DECISIONS, decisions, rules
from lab.handover.store import EpisodeReplay, MemoryRecorder, Store, audit, row
from lab.handover.traffic import (
    MIX,
    NEW_CASES,
    UNDECIDED,
    WORKFLOWS,
    handover_task,
    make_case,
    pilot_mix,
    pilot_tasks,
)


@pytest.fixture(scope="module")
def customer():
    return make_customer(0)


# --- the requirement ------------------------------------------------------------------------------


def test_zero_failures_take_the_rule_of_three():
    assert runs_needed(0.999) == 2995
    assert runs_needed(0.99) == 299
    assert isclose(upper_bound(0, 2995), 0.001, rel_tol=1e-3)


def test_every_allowed_failure_costs_about_1600_runs():
    assert runs_needed(0.999, 1) == 4742
    assert runs_needed(0.999, 2) == 6294
    assert upper_bound(1, 4742) <= 0.001 < upper_bound(1, 4741)


def test_the_upper_bound_matches_the_binomial():
    # Clopper-Pearson for 3 failures in 1000: 0.00775 (tables)
    assert isclose(upper_bound(3, 1000), 0.00775, abs_tol=5e-5)


def test_an_agent_at_the_target_rarely_passes():
    assert isclose(go_probability(0.001, 2995), 0.05, abs_tol=1e-3)
    q = true_rate_for(0.8, 2995)
    assert 7e-5 < q < 8e-5
    assert isclose(go_probability(q, 2995), 0.8, abs_tol=1e-6)


def test_a_no_go_is_cheap():
    assert isclose(expected_runs(0.01, 3000), 100, rel_tol=1e-3)
    assert expected_runs(0.0, 3000) == 3000


def test_suite_bounds_lie_between_tasks_and_runs():
    b = suite_bounds(1900, 4, 0.5)
    assert b.independent < b.design < b.assumption_free
    assert isclose(b.design, upper_bound(0, round(1900 * 4 / 2.5)), rel_tol=1e-3)
    assert suite_bounds(100, 4, 1.0).design == pytest.approx(upper_bound(0, 100))


# --- the signed rules -----------------------------------------------------------------------------


def test_rules_grow_with_the_decisions(customer):
    v1, signed, v2 = (rules(customer, v) for v in ("v1", "signed", "v2"))
    assert v1["rma"] == signed["rma"] == v2["rma"]
    assert "Decision D2" in signed["visit"] and "Decision D2" not in v1["visit"]
    assert "Decision D5" in v2["escalation"] and "Decision D5" not in signed["escalation"]
    assert [d.id for d in decisions("signed")] == ["D1", "D2", "D3", "D4"]
    assert len(decisions("v2")) == len(DECISIONS)
    with pytest.raises(ValueError):
        rules(customer, "v3")


def test_the_env_uses_the_signed_text(customer):
    task = handover_task(customer, "visit", 0)
    tools = {t.name: t for t in Env(task, customer, rules=rules(customer, "signed")).tools()}
    assert "Decision D2" in tools["load_skill"].fn(name="visit")
    tools = {t.name: t for t in Env(task, customer).tools()}
    assert "Decision D2" not in tools["load_skill"].fn(name="visit")


# --- the tasks ------------------------------------------------------------------------------------


def test_handover_tasks_are_single_tickets_from_the_mix(customer):
    for w in WORKFLOWS:
        tasks = [handover_task(customer, w, i) for i in range(200)]
        assert len({t.id for t in tasks}) == 200
        assert all(len(t.tickets) == 1 and t.tickets[0].kind == w for t in tasks)
        cases = {t.tickets[0].case for t in tasks}
        assert cases <= set(MIX[w]) | {"slot", "no-slot"}
        assert handover_task(customer, w, 7) == tasks[7]


def test_the_oracle_passes_every_kind_of_task(customer):
    signed, v2 = rules(customer, "signed"), rules(customer, "v2")
    for w in WORKFLOWS:
        for i in range(60):
            task = handover_task(customer, w, i)
            assert play(Env(task, customer, rules=signed), "oracle").env.verdict().passed
    for case in NEW_CASES:
        for i in range(10):
            task = make_case(customer, case, i)
            assert play(Env(task, customer, rules=v2), "oracle").env.verdict().passed


def test_new_cases_are_not_in_the_suite_and_change_what_they_should(customer):
    assert not set(NEW_CASES) & {c for cs in CASES.values() for c in cs}
    half = int(customer.policy["escalation_hours"]) // 2
    t = make_case(customer, "premium-at-half", 0).tickets[0]
    assert t.account.plan == "Premium" and t.account.open_hours == half and t.expected == ()
    assert make_case(customer, "reopened", 0).tickets[0].expected[0][0] == "escalation"
    assert "of the same customer" in make_case(customer, "booked-other", 0).tickets[0].history[-1]


def test_the_pilot_mix_adds_the_new_cases(customer):
    mix = pilot_mix()
    for cases in mix.values():
        assert isclose(sum(cases.values()), 1.0)
    week = pilot_tasks(customer, 200)
    assert len({t.id for t in week}) == 200
    assert any(t.tickets[0].case in NEW_CASES for t in week)


# --- the gate -------------------------------------------------------------------------------------


def rows(passed):
    return [{"task": f"t{i}", "passed": p, "cost_usd": 0.001} for i, p in enumerate(passed)]


def test_the_gate_says_go_only_after_the_full_plan():
    plan = Plan()
    assert plan.runs == 3000 and plan.batches() == 12
    assert decide(rows([True] * 3000)) == ("go", 3000)
    assert decide(rows([True] * 2999)) == ("open", 2999)
    assert decide(rows([True] * 3200)) == ("go", 3000)


def test_the_gate_stops_after_the_batch_with_the_first_failure():
    passed = [True] * 600
    passed[310] = False
    assert decide(rows(passed)) == ("no-go", 500)
    r = gate_result(rows(passed), "rma", "anthropic")
    assert (r.decision, r.runs, r.failures, r.first_failure, r.failed) == (
        "no-go",
        500,
        1,
        310,
        ("t310",),
    )
    assert r.bound > 0.001 and isclose(r.cost_usd, 0.5)


def test_modes_and_routing():
    results = [
        gate_result(rows([True] * 3000), "visit", "openai"),
        gate_result(rows([False] + [True] * 249), "rma", "openai"),
    ]
    m = modes(results, "openai")
    assert m == {"visit": "live", "rma": "assist"}
    assert route(["visit", "rma", "firmware"], m) == [
        ("visit", "live"),
        ("rma", "assist"),
        ("firmware", "person"),
    ]


# --- the pilot and the flywheel --------------------------------------------------------------------


def test_the_team_errs_at_the_assumed_rate(customer):
    week = pilot_tasks(customer)
    right = [
        {"task": t.id, "writes": [list(w) for w in t.tickets[0].expected], "passed": True}
        for t in week
    ]
    counts = tally([compare(t, o) for t, o in zip(week, right, strict=True)])
    assert counts["agent wrong"] == 0 and counts["both wrong"] == 0
    assert 0 < counts["team wrong"] <= 3 * TEAM_ERROR * len(week)


def test_a_case_the_rules_do_not_cover_goes_to_the_customer(customer):
    task = make_case(customer, "reopened", 0, prefix="pilot")
    c = compare(task, {"writes": [], "passed": False})
    assert c.verdict == "not covered" and c.case in UNDECIDED


def test_the_flywheel_turns_failures_into_cases(customer):
    tasks = [make_case(customer, c, 0, prefix="fw") for c in NEW_CASES]
    tasks.append(handover_task(customer, "rma", 0))
    outcomes = [{"writes": [], "passed": False} for _ in tasks]
    work = items([compare(t, o) for t, o in zip(tasks, outcomes, strict=True)])
    by_case = {i.case: i for i in work}
    assert by_case["reopened"].action == "customer decides, then new case"
    assert by_case["booked-other"].action == "new case in the suite"
    in_suite = handover_task(customer, "rma", 0).tickets[0].case
    if in_suite in by_case:
        assert by_case[in_suite].action == "more weight in the suite"
    assert "reopened" in new_cases(work) and set(new_cases(work)) <= set(NEW_CASES)


# --- the store ------------------------------------------------------------------------------------


def test_a_recorded_episode_replays_to_its_row(customer, tmp_path):
    task = make_case(customer, "escalated-other", 0)
    t = task.tickets[0].ticket
    script = [
        [ToolCall("1", "get_ticket", {"ticket": t})],
        [ToolCall("2", "escalate_ticket", {"ticket": t, "summary": "late"})],
        f"{t}: escalated.",
    ]

    def server(req):  # a transport that answers in Anthropic's format from the script
        step = len(server.seen)
        server.seen.append(req)
        item = script[step]
        if isinstance(item, str):
            content, stop = [{"type": "text", "text": item}], "end_turn"
        else:
            c = item[0]
            content = [{"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}]
            stop = "tool_use"
        body = {"id": "m", "type": "message", "role": "assistant", "model": "fake",
                "content": content, "stop_reason": stop, "usage": {"input_tokens": 10, "output_tokens": 5}}  # fmt: skip
        return body, 0.0

    server.seen = []
    from lab.clients import AnthropicClient

    recorder = MemoryRecorder(server, tmp_path / "x", meta={}, digest=True)
    run = rollout(AnthropicClient("claude-haiku-5-5", recorder), task, customer)
    assert run.passed
    store = Store(tmp_path / "store.json", {"synthetic": True})
    store.add(row(run), recorder.interactions, keep=True)
    store.save()
    loaded = Store.load(tmp_path / "store.json")
    assert json.loads((tmp_path / "store.json").read_text())["meta"]["synthetic"] is True
    assert isinstance(loaded.replay(task.id), EpisodeReplay)
    problems = audit(
        loaded,
        {task.id: task},
        lambda tr: AnthropicClient("claude-haiku-5-5", tr),
        lambda client, tk: rollout(client, tk, customer),
    )
    assert problems == []
    loaded.outcomes[0]["passed"] = False  # a row that no longer follows from its recording
    assert audit(loaded, {task.id: task}, lambda tr: AnthropicClient("claude-haiku-5-5", tr),
                 lambda client, tk: rollout(client, tk, customer)) == [f"{task.id}: passed"]  # fmt: skip


def test_scripted_runs_have_rows(customer):
    task = handover_task(customer, "escalation", 3)
    t = task.tickets[0].ticket
    llm = ScriptedLLM([[ToolCall("1", "add_note", {"ticket": t, "text": "x"})], "done"])
    r = row(rollout(llm, task, customer, rules=rules(customer)))
    assert r["task"] == task.id and r["workflow"] == "escalation" and r["steps"] == 2


# --- the report -----------------------------------------------------------------------------------


def test_the_report_and_the_deployment_follow_the_gate():
    results = [
        gate_result(rows([True] * 3000), "visit", "openai"),
        gate_result(rows([False] + [True] * 249), "rma", "openai"),
        gate_result(rows([True] * 100 + [False] + [True] * 149), "escalation", "openai"),
    ]
    text = report("openai", "gpt-6-luna", results, decisions("signed"), "Suite line.")
    assert "| visit | 3,000 | 0 of 3,000 | shown: below 0.100% | **Go** | live |" in text
    assert "| rma | 250 | 1 of 250 | not shown | **No-Go** | assist |" in text
    assert "exact one-sided 95% upper bound" in text and "Open before" not in text
    noted = report("openai", "gpt-6-luna", results, decisions("signed"), "", open_points=["X."])
    assert "## Open before the next test\n\n- X." in noted
    assert "The next question" not in text
    nxt = report(
        "openai",
        "gpt-6-luna",
        results,
        decisions("signed"),
        "",
        next_costs=({"s": 0.001}, {"f": 0.1}),
    )
    assert "| s | small | 0.0010 | 30 |" in nxt and "| f | frontier | 0.1000 | 3,000 |" in nxt
    assert nxt.index("## The next question") < nxt.index("Signed for the customer")
    assert text.count("**No-Go**") == 2 and "Signed for the customer" in text
    shadow = read_env(agent_env(results, "openai", "gpt-6-luna", signed=False))
    assert set(json.loads(shadow["WORKFLOW_MODES"]).values()) == {"shadow"}
    live = read_env(agent_env(results, "openai", "gpt-6-luna", signed=True))
    assert live["MODEL"] == "gpt-6-luna" and json.loads(live["WORKFLOW_MODES"]) == {
        "rma": "assist",
        "visit": "live",
        "escalation": "assist",
    }


def test_level_one_and_ticket_errors_read_the_recorded_suite():
    from lab.handover import examples as ex

    k, n = ex.level_one(ex.SMALL["anthropic"])
    assert n > 0 and 0 <= k <= n
    text = ex.ticket_errors(ex.suite_runs(ex.SMALL["gemini"]))
    assert "tickets wrong" in text and "failed runs" in text
