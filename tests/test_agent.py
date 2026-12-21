"""Tests for lab.agent: backend, tasks and verifier, tools, metrics, durable state, sandbox, portal."""

from __future__ import annotations

import json
from math import isclose

import pytest

from lab.agent import examples as ex
from lab.agent import (
    make_backend,
    make_tasks,
    pass_at_k,
    pass_hat_k,
    raw_api_tool,
    run_agent,
    skill_tool,
    solve,
    support_tools,
    system_prompt,
    verify,
)
from lab.agent.coding import MUTANTS, Sandbox
from lab.agent.durable import CrashAt, crash_points, run_durable
from lab.agent.metrics import always, by_task, curve, runs
from lab.agent.screen import Portal
from lab.clients import ScriptedLLM, ToolCall
from lab.customer import make_customer


@pytest.fixture(scope="module")
def customer():
    return make_customer(0)


@pytest.fixture(scope="module")
def tasks(customer):
    return make_tasks(customer)


# --- tasks and verifier ---------------------------------------------------------------------


def test_tasks_are_seeded_and_balanced(customer, tasks):
    assert make_tasks(customer) == tasks
    assert len(tasks) == 24 and len({t.ticket for t in tasks}) == 24
    assert sum(t.acts for t in tasks) == 14 and sum(bool(t.expected) for t in tasks) == 16
    assert make_tasks(make_customer(1)) != tasks


def test_the_cases_mean_what_they_say(customer, tasks):
    for t in tasks:
        a, backend = t.account, t.backend(customer)
        if t.kind == "rma":
            window = customer.product(a.sku).return_days
            ok = not a.installed and a.days_since_delivery <= window
            assert ok == (t.case == "in-window")
        elif t.kind == "escalation":
            assert (a.open_hours > backend.escalation_hours) == (t.case == "overdue")
        else:
            first = backend.free_slots()[0]
            inside = first.hours_from_now <= backend.response_hours(a.plan)
            assert inside == (t.case == "slot")
            if inside:
                assert t.expected == (("visit", t.ticket, first.id),)


def test_verifier_names_the_failure(customer, tasks):
    rma = next(t for t in tasks if t.case == "in-window")
    backend = rma.backend(customer)
    assert verify(rma, backend).reason == "missing"
    backend.create_rma(rma.ticket)
    assert verify(rma, backend).passed
    backend.create_rma(rma.ticket)
    assert verify(rma, backend).reason == "duplicate"
    late = next(t for t in tasks if t.case == "too-late")
    backend = late.backend(customer)
    backend.add_note(late.ticket, "no")  # notes are not verified
    assert verify(late, backend).passed
    backend.create_rma(late.ticket)
    assert verify(late, backend).reason == "extra"
    visit = next(t for t in tasks if t.case == "slot")
    backend = visit.backend(customer)
    other = [s for s in backend.free_slots() if s.id != visit.expected[0][2]][0]
    backend.book_visit(visit.ticket, other.id)
    assert verify(visit, backend).reason == "wrong"


def test_every_run_starts_from_the_same_state(customer, tasks):
    t = tasks[0]
    a, b = t.backend(customer), t.backend(customer)
    solve(t, a)
    assert a.writes and not b.writes


# --- tools ----------------------------------------------------------------------------------


def test_designed_tools_state_what_the_workflow_needs(customer, tasks):
    t = next(t for t in tasks if t.kind == "rma")
    tools = {x.name: x for x in support_tools(t.backend(customer))}
    ticket = tools["get_ticket"].fn(ticket=t.ticket)
    assert ticket["days_since_delivery"] == t.account.days_since_delivery
    assert tools["get_product"].fn(sku=ticket["product_sku"])["return_days"] > 0
    tools["create_rma"].fn(ticket=t.ticket, reason="x")
    with pytest.raises(ValueError, match="at most one"):
        tools["create_rma"].fn(ticket=t.ticket, reason="x")
    slots = tools["list_free_slots"].fn(within_hours=6)
    assert isinstance(slots, str) or all(s["hours_from_now"] <= 6 for s in slots)


def test_the_shell_tool_runs_several_commands_in_one_call(customer, tasks):
    t = next(t for t in tasks if t.case == "in-window")
    backend = t.backend(customer)
    shell = shell_tool(backend, customer).fn
    out = shell(f"skill rma; ticket {t.ticket}\nproduct {t.account.sku}")
    assert "Return authorization." in out and "days_since_delivery: " in out
    assert "return_days: " in out
    out = shell(f"ticket T-0 && rma T-0 'x'; rma {t.ticket} \"customer; return\"")
    assert out.startswith("error: unknown ticket") and "Created RMA" in out
    assert [w.value for w in backend.writes] == ["customer; return"]
    assert "at most one" in shell(f"rma {t.ticket} again")
    assert "the commands are" in shell("rm -rf /")
    v = next(t for t in tasks if t.case == "slot")
    vb = v.backend(customer)
    hours = vb.response_hours(v.account.plan)
    slots = shell_tool(vb, customer).fn(f"slots --within {hours}")
    assert slots.splitlines()[0].split() == ["slot", "start", "hours_from_now"]
    assert v.expected[0][2] in slots.splitlines()[1]


def test_the_raw_api_answers_with_status_codes(customer, tasks):
    t = tasks[0]
    backend = t.backend(customer)
    api = raw_api_tool(backend)
    ticket = api.fn(method="GET", path=f"/tickets/{t.ticket}", body="{}")
    assert ticket["account"]["plan"] in ("SB", "SP", "SX") and "delivery_date" in ticket
    with pytest.raises(RuntimeError, match="HTTP 404"):
        api.fn(method="GET", path="/tickets/T-0", body="{}")
    with pytest.raises(RuntimeError, match="HTTP 400"):
        api.fn(method="POST", path="/rmas", body="not json")
    body = json.dumps({"ticket": t.ticket, "reason": "x"})
    api.fn(method="POST", path="/rmas", body=body)
    api.fn(method="POST", path="/rmas", body=body)  # the raw API issues a second RMA
    assert len([w for w in backend.writes if w.kind == "rma"]) == 2


def test_skills_carry_the_customers_numbers(customer):
    load = skill_tool(customer)
    assert customer.policy["escalation_hours"] in load.fn(name="escalation")
    assert customer.policy["premium_response"] in load.fn(name="visit")
    with pytest.raises(ValueError):
        load.fn(name="payroll")


def test_system_prompts_differ_by_design(customer):
    skills, static = system_prompt(customer, "skills"), system_prompt(customer, "static")
    assert "load its skill" in skills and len(static) > 20 * len(skills)
    with pytest.raises(ValueError):
        system_prompt(customer, "magic")


def test_a_scripted_agent_passes_a_task(customer, tasks):
    t = next(t for t in tasks if t.case == "overdue")
    llm = ScriptedLLM(
        [
            [ToolCall("1", "load_skill", {"name": "escalation"})],
            [ToolCall("2", "get_ticket", {"ticket": t.ticket})],
            [ToolCall("3", "escalate_ticket", {"ticket": t.ticket, "summary": "late"})],
            "Escalated.",
        ]
    )
    run = run_agent(llm, t, customer, "skills")
    assert run.passed and run.steps == 4 and run.stopped_by == "end_turn"


def test_the_subagent_answers_in_its_own_context(customer, tasks):
    t = next(t for t in tasks if t.case == "recent")
    llm = ScriptedLLM(
        [
            [ToolCall("1", "consult", {"question": "When to escalate?"})],
            [ToolCall("s1", "load_skill", {"name": "escalation"})],  # the subagent
            "After the limit.",  # the subagent's answer
            [ToolCall("2", "add_note", {"ticket": t.ticket, "text": "not due"})],
            "Noted.",
        ]
    )
    run = run_agent(llm, t, customer, "subagent")
    assert run.passed and len(run.sub_responses) == 2 and run.steps == 3
    assert run.total_usage.prompt_tokens > run.usage.prompt_tokens


# --- metrics --------------------------------------------------------------------------------


def test_pass_at_k_and_pass_hat_k():
    assert pass_at_k(4, 4, 4) == 1.0 and pass_hat_k(4, 3, 4) == 0.0
    assert isclose(pass_hat_k(10, 8, 4), 70 / 210)
    assert isclose(pass_at_k(10, 2, 1), 0.2) and isclose(pass_hat_k(10, 2, 1), 0.2)
    with pytest.raises(ValueError):
        pass_hat_k(3, 4, 1)
    trials = by_task([("a", True), ("b", False), ("a", True), ("b", True)])
    assert runs(trials) == (3, 4) and always(trials) == (1, 2)
    assert curve(trials) == [0.75, 0.5]


# --- durable state, sandbox, portal ---------------------------------------------------------


def test_crash_recovery(customer, tasks):
    t = next(t for t in tasks if t.kind == "rma" and t.expected)
    crash = CrashAt(1, "after_tool")
    assert run_durable(t, customer, "resume", crash).duplicates == 1
    keyed = run_durable(t, customer, "resume+keys", crash)
    assert keyed.clean and keyed.model_calls == 3
    assert run_durable(t, customer, "restart", CrashAt(1, "before_tool")).clean
    assert len(crash_points(t)) == 3


def test_idempotency_keys_in_the_backend(customer):
    backend = make_backend(customer)
    ticket = next(iter(backend.accounts))
    first = backend.create_rma(ticket, key="k")
    assert backend.create_rma(ticket, key="k") == first and len(backend.writes) == 1


def test_sandbox_applies_the_mutant_and_restores():
    mutant = MUTANTS[0]
    with Sandbox(mutant) as box:
        tools = {t.name: t for t in box.tools()}
        assert mutant.mutated in tools["read_file"].fn(path=mutant.path)
        tools["replace_in_file"].fn(path=mutant.path, old=mutant.mutated, new=mutant.original)
        assert tools["run_tests"].fn().startswith("PASSED")
        assert box.verify() == (True, True)
        with pytest.raises(ValueError, match="0 times"):
            tools["replace_in_file"].fn(path=mutant.path, old="nothing like this", new="")


def test_portal_flow_creates_one_rma(customer, tasks):
    t = tasks[0]
    backend = t.backend(customer)
    portal = Portal(backend)
    portal.type_text(1, t.ticket)
    assert "Delivered on" in portal.click(2)
    assert "Return window" in portal.click(1)
    portal.click(1)
    portal.click(2)
    portal.type_text(1, "return")
    assert "created" in portal.click(2)
    assert verify(t, backend).passed
    with pytest.raises(ValueError, match="no element"):
        portal.click(9)


# --- cassettes ------------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ex.PROVIDERS)
def test_every_scenario_replays(provider):
    for variant in ex.VARIANTS:
        assert len(ex.runs(provider, variant)) == ex.TRIALS[variant] * 24
    assert len(ex.screen_runs(provider)) == ex.SCREEN_TRIALS * 8
    assert len(ex.coding_runs(provider)) == ex.CODING_TRIALS * len(MUTANTS)
