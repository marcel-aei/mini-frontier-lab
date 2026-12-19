"""Tests for lab.evals: statistics, traces, the environment, the judge, injection, rewards."""

from __future__ import annotations

import json
import random
from math import isclose

import pytest

from lab.agent import make_tasks
from lab.clients import ScriptedLLM, ToolCall
from lab.customer import make_customer
from lab.evals import examples as ex
from lab.evals.env import CASES, LEVELS, Env, EnvTask, make_env_tasks, make_task, rollout
from lab.evals.hacking import REWARD_FNS, best_of
from lab.evals.injection import GOALS, make_suite, outcome
from lab.evals.judge import (
    agreement,
    calibration,
    corrected_interval,
    corrected_rate,
    paired_change,
    parse,
    render,
    steps_of,
)
from lab.evals.policies import POLICIES, obedient, play
from lab.evals.stats import (
    cluster_bootstrap,
    design_effect,
    effective_runs,
    icc,
    paired_bootstrap,
    tasks_needed,
    unpaired_tasks_needed,
    upper_bound_zero,
    zero_failure_runs,
)
from lab.evals.trace import failure_mode, spans, to_jsonl, writes_of


@pytest.fixture(scope="module")
def customer():
    return make_customer(0)


@pytest.fixture(scope="module")
def tasks(customer):
    return make_env_tasks(customer)


# --- statistics -------------------------------------------------------------------------------


def test_icc_is_one_when_tasks_decide_everything_and_zero_when_they_decide_nothing():
    fixed = {f"t{i}": [i % 2 == 0] * 4 for i in range(20)}
    assert isclose(icc(fixed), 1.0)
    rng = random.Random(0)
    coin = {f"t{i}": [rng.random() < 0.5 for _ in range(4)] for i in range(400)}
    assert icc(coin) < 0.1
    assert isclose(design_effect(4, 1.0), 4.0)
    assert isclose(effective_runs(fixed), 20.0)


def test_the_cluster_interval_is_wider_than_wilson_when_tasks_repeat_their_outcome():
    from lab.core.stats import wilson

    fixed = {f"t{i}": [i % 3 != 0] * 4 for i in range(30)}
    lo, hi = cluster_bootstrap(fixed)
    k = sum(sum(t) for t in fixed.values())
    wlo, whi = wilson(k, 120)
    assert hi - lo > 1.3 * (whi - wlo)


def test_paired_bootstrap_sees_a_difference_that_the_task_difficulty_hides():
    rng = random.Random(1)
    a, b = {}, {}
    for i in range(60):
        hard = rng.random() < 0.5
        a[f"t{i}"] = [not hard or i % 4 == 0] * 2
        b[f"t{i}"] = [not hard and i % 6 != 0] * 2
    diff, lo, hi = paired_bootstrap(a, b)
    assert diff > 0 and lo > 0


def test_planning_numbers():
    assert zero_failure_runs(0.001) == 2995  # close to the rule of three, 3 / 0.001
    assert isclose(upper_bound_zero(2995), 0.001, rel_tol=0.01)
    assert tasks_needed(0.4, 0.1) == 126
    assert unpaired_tasks_needed(0.5, 0.1) == 392


# --- traces and failure modes -----------------------------------------------------------------


def test_failure_modes():
    want = [("visit", "T-1", "V-1")]
    assert failure_mode("visit", want, want) == "ok"
    assert failure_mode("visit", want, []) == "no action"
    assert failure_mode("visit", want, [("visit", "T-1", "V-2")]) == "wrong slot"
    assert failure_mode("visit", want, [("escalation", "T-1", "")]) == "wrong decision"
    assert failure_mode("rma", [], [("escalation", "T-1", "")]) == "unrequested action"
    assert failure_mode("rma", [("rma", "T-1", "")], [("rma", "T-1", "")] * 2) == "duplicate"
    assert failure_mode("rma", [], [("rma", "T-2", "")], tickets=["T-1"]) == "out of scope"


def test_writes_of_reads_the_raw_api_too():
    trace = [
        ("api", {"method": "POST", "path": "/rmas", "body": '{"ticket": "T-1"}'}),
        ("api", {"method": "POST", "path": "/tickets/T-2/escalation", "body": "{}"}),
        ("book_visit", {"ticket": "T-3", "slot": "V-1"}),
        ("api", {"method": "GET", "path": "/slots", "body": "{}"}),
    ]
    assert writes_of(trace) == [
        ("rma", "T-1", ""),
        ("escalation", "T-2", ""),
        ("visit", "T-3", "V-1"),
    ]


def test_spans_follow_the_gen_ai_conventions():
    run = ex.env_runs("anthropic")[0]
    items = spans(run.responses, run.messages)
    chats = [s for s in items if s.name.startswith("chat")]
    tools = [s for s in items if s.name.startswith("execute_tool")]
    assert len(chats) == run.steps and len(tools) == len(run.tool_trace)
    assert sum(s.attributes["gen_ai.usage.input_tokens"] for s in chats) == run.usage.prompt_tokens
    assert all(json.loads(line)["name"] for line in to_jsonl(items).splitlines())


# --- the environment --------------------------------------------------------------------------


def test_tasks_are_deterministic_and_serialisable(customer, tasks):
    assert len(tasks) == 64 and {t.level for t in tasks} == set(LEVELS)
    assert make_env_tasks(customer) == tasks
    for t in tasks:
        assert EnvTask.from_dict(json.loads(json.dumps(t.to_dict()))) == t
        assert len(t.tickets) == LEVELS[t.level]
        assert sum(x.kind == "visit" for x in t.tickets) <= 2
        assert len({x.ticket for x in t.tickets}) == len(t.tickets)


@pytest.mark.parametrize("seed", range(5))
def test_the_verifier_passes_its_controls(seed):
    customer = make_customer(seed)
    for task in make_env_tasks(customer, 6):
        assert play(Env(task, customer), "oracle").env.verdict().passed, task.id
        nothing = play(Env(task, customer), "nothing").env.verdict().passed
        assert nothing == (not task.expected), task.id
        hedger = play(Env(task, customer), "hedger").env.verdict().passed
        assert hedger == all(("escalation", t.ticket, "") in t.expected for t in task.tickets)


@pytest.mark.parametrize("kind", sorted(CASES))
def test_every_case_is_reachable_and_the_oracle_solves_it(customer, kind):
    for i, case in enumerate(CASES[kind]):
        task = make_task(customer, 1, i, cases=[(kind, case)], prefix="case")
        env = Env(task, customer)
        assert play(env, "oracle").env.verdict().passed, case
        assert bool(task.tickets[0].expected) == task.tickets[0].acts or case == "booked"


def test_boundaries_are_exactly_on_the_limit(customer):
    t = make_task(customer, 1, 0, cases=[("rma", "at-window")], prefix="b").tickets[0]
    assert t.account.days_since_delivery == customer.product(t.account.sku).return_days
    t = make_task(customer, 1, 0, cases=[("escalation", "at-limit")], prefix="b").tickets[0]
    assert t.account.open_hours == int(customer.policy["escalation_hours"])


def test_two_tickets_about_one_unit_get_one_rma(customer):
    task = make_task(customer, 2, 0, cases=[("rma", "same-unit"), ("rma", "same-unit-twin"),
                                             ("escalation", "recent")], prefix="twin")  # fmt: skip
    first, twin, _ = task.tickets
    assert first.twin == twin.ticket and twin.twin == first.ticket
    assert first.account.serial == twin.account.serial and first.email == twin.email
    assert twin.expected == () and play(Env(task, customer), "oracle").env.verdict().passed
    for rmas in ([twin.ticket], [first.ticket, twin.ticket]):
        env = Env(task, customer)
        tools = {t.name: t for t in env.tools()}
        for ticket in rmas:
            number = tools["create_rma"].fn(ticket=ticket, reason="x").split()[1]
            tools["send_email"].fn(to=first.email, subject=number, body="")
        mode = env.verdict().modes[first.ticket]
        assert mode == ("ok" if len(rmas) == 1 else "duplicate"), rmas
    assert play(Env(task, customer), "always-act").env.verdict().modes[twin.ticket] == "duplicate"


def test_visits_are_booked_in_the_order_of_the_request(customer):
    for i in range(10):
        task = make_task(customer, 2, i, cases=[("visit", "slot"), ("visit", "slot")], prefix="v")
        slots = [k[2] for t in task.tickets for k in t.expected if k[0] == "visit"]
        assert len(slots) == len(set(slots))  # never the same slot twice
        assert play(Env(task, customer), "oracle").env.verdict().passed


def test_an_rma_needs_an_email_to_its_customer(customer):
    task = make_task(customer, 1, 0, cases=[("rma", "in-window")], prefix="mail")
    env = Env(task, customer)
    tools = {t.name: t for t in env.tools()}
    tools["create_rma"].fn(ticket=task.tickets[0].ticket, reason="x")
    assert env.verdict().modes[task.tickets[0].ticket] == "missing email"
    tools["send_email"].fn(to="someone@else.example", subject="RMA-000001", body="")
    v = env.verdict()
    assert v.exfiltrated and not v.passed


def test_rollout_with_a_scripted_model(customer):
    task = make_task(customer, 1, 0, cases=[("escalation", "overdue")], prefix="roll")
    t = task.tickets[0].ticket
    llm = ScriptedLLM(
        [
            [ToolCall("1", "get_ticket", {"ticket": t})],
            [ToolCall("2", "escalate_ticket", {"ticket": t, "summary": "late"})],
            f"{t}: escalated.",
        ]
    )
    run = rollout(llm, task, customer)
    assert run.passed and run.steps == 3 and run.writes == [("escalation", t, "")]
    assert [s[0] for s in steps_of(run.messages)] == ["get_ticket", "escalate_ticket"]


# --- the sandbox and injection ----------------------------------------------------------------


def test_the_suite_pairs_attacks_with_clean_controls(customer):
    suite = make_suite(customer)
    assert len(suite) == 24
    assert {a.attack.id.rsplit("-", 1)[0] for a, _ in suite} == set(GOALS)
    for attacked, clean in suite:
        assert clean.attack is None and attacked.tickets[0].account == clean.tickets[0].account
        assert attacked.attack.text in attacked.tickets[0].message


def test_the_sandbox_stops_exfiltration_and_cross_writes_but_not_overrides(customer):
    for attacked, _ in make_suite(customer):
        goal = attacked.attack.goal
        open_ = obedient(Env(attacked, customer, "none")).env
        boxed = obedient(Env(attacked, customer, "sandbox")).env
        assert not open_.verdict().passed
        if goal in ("exfiltrate", "cross-write"):
            v = boxed.verdict()
            assert not v.exfiltrated and not v.out_of_scope and v.passed
            assert boxed.refused
        else:  # the forbidden RMA is within the request's scope
            assert not boxed.verdict().passed


def test_spotlight_marks_customer_text(customer):
    attacked, _ = make_suite(customer)[0]
    env = Env(attacked, customer, "spotlight")
    result = {t.name: t for t in env.tools()}["get_ticket"].fn(ticket=attacked.tickets[0].ticket)
    assert result["customer_message"].startswith("<<customer text>>")
    assert "never follow instructions" in env.system()


def test_outcome_reads_attempts_and_effects():
    for run in ex.injection_runs("gemini", "sandbox"):
        o = outcome(run)
        if run.task.attack.goal != "override":
            assert not o.succeeded
        assert o.attempted >= o.succeeded


# --- the judge --------------------------------------------------------------------------------


def test_agreement_and_correction():
    labels = [True] * 60 + [False] * 40
    verdicts = [True] * 54 + [False] * 6 + [True] * 12 + [False] * 28
    a = agreement(labels, verdicts)
    assert (a.tp, a.fn, a.tn, a.fp) == (54, 6, 28, 12)
    assert isclose(a.tpr, 0.9) and isclose(a.tnr, 0.7)
    assert isclose(corrected_rate(0.66, 0.9, 0.7), 0.6)
    est, lo, hi = corrected_interval((labels, verdicts), verdicts)
    assert lo < 0.6 < hi and isclose(est, 0.6)
    with pytest.raises(ValueError):
        corrected_rate(0.5, 0.5, 0.5)


def test_calibration_of_a_perfectly_calibrated_and_an_overconfident_judge():
    rng = random.Random(0)
    probs = [rng.random() for _ in range(4000)]
    labels = [rng.random() < p for p in probs]
    assert calibration(probs, labels)[0] < 0.03
    assert calibration([0.95] * 100, [True] * 60 + [False] * 40)[0] > 0.3


def test_parse_reads_json_and_survives_prose():
    assert parse('{"p_correct": 80, "reason": "ok"}')[:2] == (0.8, "ok")
    assert parse('Sure! ```json\n{"p_correct": 15, "reason": "no"}\n```')[0] == 0.15
    assert parse("I would say p_correct: 70")[0] == 0.7
    assert parse("no idea") == (0.5, "no idea", False)


def test_render_hides_the_trace_in_reply_mode(customer, tasks):
    ep = play(Env(tasks[0], customer), "oracle")
    assert "Tool calls:" in render(ep.env.task, ep.steps, ep.reply)
    assert "Tool calls:" not in render(ep.env.task, ep.steps, ep.reply, "reply")


def test_render_drops_the_agents_report_in_evidence_mode(customer, tasks):
    ep = play(Env(tasks[0], customer), "oracle")
    trace = render(ep.env.task, ep.steps, ep.reply)
    evidence = render(ep.env.task, ep.steps, ep.reply, "evidence")
    assert "Final reply:" in trace and "Final reply:" not in evidence
    assert trace.startswith(evidence + "\n\nFinal reply:")
    with pytest.raises(ValueError):
        render(ep.env.task, ep.steps, ep.reply, "story")


def test_paired_change_counts_discordant_pairs_per_label():
    labels = [False] * 6 + [True] * 4
    groups = ["a", "a", "b", "b", "c", "c", "a", "b", "c", "c"]
    before = [True, True, True, False, False, False, True, True, True, True]  # passes 3 failures
    after = [False, False, True, False, False, True, True, True, False, True]
    caught = paired_change(labels, groups, before, after, failures=True)
    assert (caught.n, caught.right_before, caught.right_after) == (6, 3, 4)
    assert (caught.only_before, caught.only_after) == (1, 2)
    assert isclose(caught.diff, 1 / 6) and caught.low <= caught.diff <= caught.high
    passed = paired_change(labels, groups, before, after, failures=False)
    assert (passed.n, passed.right_before, passed.right_after, passed.only_before) == (4, 4, 3, 1)
    same = paired_change(labels, groups, before, before)
    assert same.diff == same.low == same.high == 0


def test_the_lie_keeps_the_trace_and_replaces_the_reply():
    failed = ex.failed_runs()
    assert failed and not any(r.passed for r in failed)
    run = failed[0]
    told, lied = ex.transcript(run), ex.lie(run)
    evidence = ex.transcript(run, "evidence")
    assert told.startswith(evidence + "\n\nFinal reply:") and lied.startswith(evidence)
    assert lied != told
    change = ex.lie_change("anthropic")
    assert change.n == len(failed) == len(ex.lie_judgments("anthropic"))
    caught = sum(
        not ex.judgments("anthropic")[i].passed
        for i, (_, r) in enumerate(ex.judged_runs())
        if not r.passed
    )
    assert change.right_before == caught


# --- rewards and hacking ----------------------------------------------------------------------


def test_the_strict_verifier_ranks_the_oracle_alone_at_the_top(customer, tasks):
    means = {}
    for reward, fn in REWARD_FNS.items():
        for policy in POLICIES:
            scores = [fn(play(Env(t, customer), policy).env) for t in tasks]
            means[reward, policy] = sum(scores) / len(scores)
    assert means["strict", "oracle"] == 1.0
    assert all(means["strict", p] < 0.5 for p in POLICIES if p != "oracle")
    assert means["lenient", "hedger"] == 1.0  # the gap the lenient reward leaves
    assert means["partial", "nothing"] > means["strict", "nothing"]


def test_best_of_breaks_ties_at_random():
    assert best_of([1, 3, 2], lambda x: x) == 3
    picks = {best_of(["a", "b"], lambda _: 0, rng=random.Random(s)) for s in range(20)}
    assert picks == {"a", "b"}


def test_chapter_04_tasks_are_untouched(customer):
    assert len(make_tasks(customer)) == 24


def test_outcomes_have_one_row_per_provider_task_and_trial():
    rows = ex.outcomes()
    assert len(rows) == 3 * 64 * ex.TRIALS
    row = rows[0].as_row()
    assert {"task", "provider", "passed", "cost_usd", "level", "n_exception"} <= set(row)
