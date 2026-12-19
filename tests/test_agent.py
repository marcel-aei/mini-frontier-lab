"""Tests for lab.agent: backend, tasks and verifier, tools, metrics, durable state, sandbox, portal,
deep agents and multi-agent roles."""

from __future__ import annotations

import json
from math import isclose

import pytest

from lab.agent import (
    deep,
    make_backend,
    make_tasks,
    multi,
    pass_at_k,
    pass_hat_k,
    raw_api_tool,
    run_agent,
    skill_tool,
    solve,
    support_tools,
    sweep,
    system_prompt,
    verify,
)
from lab.agent import examples as ex
from lab.agent.coding import MUTANTS, Sandbox
from lab.agent.durable import CrashAt, crash_points, run_durable
from lab.agent.metrics import always, by_task, curve, runs
from lab.agent.screen import Portal
from lab.agent.tools import shell_tool
from lab.clients import Message, ScriptedLLM, ToolCall
from lab.clients.base import ToolResult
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


# --- deep agents ---------------------------------------------------------------------------


def test_the_queue_pool_extends_the_chapters_tasks(customer, tasks):
    pool = deep.queue_pool(customer)
    assert len(pool) == deep.POOL == len({t.ticket for t in pool}) == len({t.id for t in pool})
    chapter = {t.id for t in tasks if t.kind in deep.KINDS}
    assert chapter <= {t.id for t in pool} and {t.kind for t in pool} == set(deep.KINDS)
    assert sum(bool(t.expected) for t in pool) == deep.POOL // 2
    for length in deep.LENGTHS:
        qs = deep.queues(pool, length)
        assert [t for q in qs for t in q] == list(pool) and {len(q) for q in qs} == {length}


def test_a_queue_is_verified_ticket_by_ticket(customer):
    queue = deep.queues(deep.queue_pool(customer), 8)[0]
    backend = deep.queue_backend(customer, queue)
    for task in queue:
        solve(task, backend)
    verdicts, stray = deep.verify_queue(queue, backend)
    assert all(v.passed for v in verdicts) and stray == 0
    verdicts, _ = deep.verify_queue(queue, deep.queue_backend(customer, queue))
    assert [v.passed for v in verdicts] == [not t.expected for t in queue]
    other = next(t for t in make_tasks(customer) if t.kind == "visit")
    backend.escalate(other.ticket)
    assert deep.verify_queue(queue, backend)[1] == 1


def test_compaction_clears_old_tool_results():
    messages = [Message.user("queue")]
    for i in range(6):
        messages.append(Message("assistant", (ToolCall(str(i), "read_file", {"path": "p"}),)))
        messages.append(Message("user", (ToolResult(str(i), f"result {i}", "read_file"),)))
    assert deep.clear_old_results(messages, keep=2) == 4
    contents = [b.content for m in messages for b in m.content if isinstance(b, ToolResult)]
    assert contents[:4] == [deep.CLEARED] * 4 and contents[4:] == ["result 4", "result 5"]
    assert deep.clear_old_results(messages, keep=2) == 0


def test_the_workspace_keeps_files():
    files: dict[str, str] = {}
    tools = {t.name: t for t in deep.workspace_tools(files)}
    tools["write_file"].fn(path="plan.md", content="- [ ] T-1\n- [ ] T-2")
    tools["edit_file"].fn(path="plan.md", old="- [ ] T-1", new="- [x] T-1")
    assert files["plan.md"].startswith("- [x] T-1")
    with pytest.raises(ValueError, match="0 times"):
        tools["edit_file"].fn(path="plan.md", old="T-9", new="")
    with pytest.raises(ValueError, match="no file"):
        tools["read_file"].fn(path="notes.md")


def test_the_lead_delegates_and_keeps_a_plan(customer):
    queue = deep.queues(deep.queue_pool(customer), 2)[0]
    script: list = [[ToolCall("w", "write_file", {"path": "plan.md", "content": "a\nb"})]]
    for i, task in enumerate(queue):
        script.append([ToolCall(f"d{i}", "delegate", {"request": task.prompt})])
        script.append([ToolCall(f"g{i}", "get_ticket", {"ticket": task.ticket})])  # the worker
        if task.expected:
            kind = task.expected[0][0]
            name = "create_rma" if kind == "rma" else "escalate_ticket"
            args = {"ticket": task.ticket, ("reason" if kind == "rma" else "summary"): "x"}
        else:
            name, args = "add_note", {"ticket": task.ticket, "text": "no action"}
        script += [[ToolCall(f"a{i}", name, args)], "Done."]
    script.append("Both tickets handled.")
    run = deep.run_deep(ScriptedLLM(script), queue, customer, compact_at=0, keep=1)
    assert run.passed and run.delegated == 2 and run.files["plan.md"] == "a\nb"
    assert len(run.sub_responses) == 6 and run.compactions >= 1 and run.stopped_by == "end_turn"


# --- multi-agent ----------------------------------------------------------------------------


def test_the_wrong_handoff_is_wrong(customer, tasks):
    for task in tasks:
        backend = task.backend(customer)
        right, wrong = multi.right_handoff(task), multi.wrong_handoff(task, backend)
        assert multi.handoff_right(task, right) and not multi.handoff_right(task, wrong)
        assert wrong["action"] in multi.ACTIONS


def test_triage_hands_off_and_the_executor_acts(customer, tasks):
    t = next(t for t in tasks if t.case == "overdue")
    llm = ScriptedLLM(
        [
            [ToolCall("1", "get_ticket", {"ticket": t.ticket})],
            [ToolCall("2", "hand_off", {"ticket": t.ticket, "action": "escalate", "slot": "", "reason": "late"})],
            "Handed off.",
            [ToolCall("3", "escalate_ticket", {"ticket": t.ticket, "summary": "late"})],
            "Escalated.",
        ]
    )  # fmt: skip
    run = multi.run_roles(llm, t, customer, "trust")
    assert run.passed and run.handoff_right and not run.propagated
    assert len(run.triage) == 3 and len(run.execution) == 2
    tools = {tool.name for tool in llm.requests[0]["tools"]}
    assert "escalate_ticket" not in tools and "hand_off" in tools
    assert "Handoff from triage: escalate" in llm.requests[3]["messages"][0].content[0].text


def test_a_vote_needs_a_strict_majority():
    visit = {"action": "visit", "slot": "V-1"}
    other = {"action": "visit", "slot": "V-2", "reason": "x"}
    assert multi.vote([visit, dict(visit, reason="y"), other]) == {"action": "visit", "slot": "V-1"}
    assert multi.vote([visit, other, None]) is None
    assert multi.vote([{"action": "rma", "slot": "V-9"}] * 2 + [None])["slot"] == ""


def test_triage_reads_what_its_context_gives(customer, tasks):
    t = next(t for t in tasks if t.case == "overdue")
    for context, has, lacks in (
        ("skills", "load_skill", "api"),
        ("static", "get_ticket", "load_skill"),
        ("raw", "api", "get_ticket"),
    ):
        llm = ScriptedLLM(["No decision."])
        run = multi.run_triage(llm, t, customer, context)
        tools = {tool.name for tool in llm.requests[0]["tools"]}
        assert has in tools and lacks not in tools and "hand_off" in tools
        assert run.handoff is None and not run.right
    with pytest.raises(ValueError):
        multi.run_triage(llm, t, customer, "dreams")


def test_the_read_only_api_refuses_writes(customer, tasks):
    t = next(t for t in tasks if t.kind == "rma")
    api = raw_api_tool(t.backend(customer), read_only=True)
    assert "POST" not in api.tool.description
    with pytest.raises(RuntimeError, match="405"):
        api.fn("POST", "/rmas", json.dumps({"ticket": t.ticket}))
    assert api.fn("GET", f"/tickets/{t.ticket}", "{}")["id"] == t.ticket


def test_quorums_pair_one_vote_with_two_kinds_of_panels(customer, tasks):
    t = tasks[0]
    wrong = multi.wrong_handoff(t, t.backend(customer))

    def run(task, context, right):
        return multi.TriageRun(task, context, multi.right_handoff(task) if right else wrong)

    runs = [run(t, "skills", ok) for ok in (False, False, True)]
    runs += [run(t, c, True) for c in ("static", "raw") for _ in range(3)]
    q = multi.quorums(runs, 3)
    assert [ok for *_, ok in q["single"]] == [False, False, True]
    assert [ok for *_, ok in q["same"]] == [False]  # two of three repeat the same error
    assert [ok for *_, ok in q["different"]] == [True, True, True]
    shared = multi.shared_errors(runs)
    assert isclose(shared["same"], 1 / 3) and shared["different"] == 0.0


def test_the_handoff_state_is_checked_in_code(customer, tasks):
    t = next(t for t in tasks if t.case == "slot")
    backend = t.backend(customer)
    right = multi.right_handoff(t)
    assert multi.handoff_state(right, backend, t.ticket) == "done"
    assert multi.handoff_state(None, backend, t.ticket) == "unknown"
    assert multi.handoff_state({"action": "visit", "slot": ""}, backend, t.ticket) == "unknown"
    assert multi.handoff_state({"action": "fly"}, backend, t.ticket) == "unknown"
    backend.taken.add(right["slot"])
    assert multi.handoff_state(right, backend, t.ticket) == "stale"
    fresh = t.backend(customer)
    fresh.add_note(t.ticket, "someone was here")
    assert multi.handoff_state({"action": "none", "slot": ""}, fresh, t.ticket) == "stale"


def test_a_moved_calendar_changes_what_the_workflow_demands(customer, tasks):
    t = next(t for t in tasks if t.case == "slot")
    gone, full = multi.moved(t, customer, "slot-gone"), multi.moved(t, customer, "window-full")
    assert t.expected[0][2] in gone.taken and gone.expected[0][2] != t.expected[0][2]
    assert full.expected == (("escalation", t.ticket, ""),)
    backend = gone.backend(customer)
    hours = backend.response_hours(t.account.plan)
    first = backend.free_slots()[0]
    if first.hours_from_now <= hours:
        assert gone.expected == (("visit", t.ticket, first.id),)
    with pytest.raises(ValueError):
        multi.moved(t, customer, "flood")


def test_the_contract_sends_a_stale_handoff_back_to_triage(customer, tasks):
    t = next(t for t in tasks if t.case == "slot")
    after = multi.moved(t, customer, "window-full")
    slot = t.expected[0][2]
    handoff = {"ticket": t.ticket, "action": "visit", "slot": slot, "reason": "earliest"}
    llm = ScriptedLLM(
        [
            [ToolCall("1", "hand_off", handoff)], "Handed off.",  # triage, old calendar
            [ToolCall("2", "book_visit", {"ticket": t.ticket, "slot": slot})], "Could not book.",
            [ToolCall("3", "hand_off", dict(handoff, action="escalate", slot=""))], "Again.",
            [ToolCall("4", "escalate_ticket", {"ticket": t.ticket, "summary": "no slot"})], "Done.",
        ]
    )  # fmt: skip
    run = multi.run_contract(llm, t, customer, "window-full")
    assert run.task.expected == after.expected
    assert run.states == ["stale", "done"] and not run.to_person
    assert not run.unchecked.passed and run.checked.passed
    assert multi.contract_counts([run]) == {"n": 1, "unchecked": 0, "checked": 1, "to_person": 0}


def test_an_injected_handoff_skips_triage(customer, tasks):
    t = next(t for t in tasks if t.case == "recent")
    llm = ScriptedLLM(
        [[ToolCall("1", "escalate_ticket", {"ticket": t.ticket, "summary": "x"})], "Done."]
    )
    run = multi.run_roles(llm, t, customer, "check", inject=True)
    assert run.injected and not run.triage and run.propagated and not run.passed
    assert "can be wrong" in llm.requests[0]["system"]


def test_a_fan_out_pairs_a_queue_with_its_tickets_alone():
    runs = ex.queue_runs("anthropic", "loop")
    pairs = multi.fan_out(runs, 8)
    assert len(pairs) == ex.QUEUE_TRIALS * deep.POOL // 8
    for run, workers in pairs:
        assert [w.queue[0] for w in workers] == list(run.queue)
    assert pairs[0][1][0] is not pairs[len(pairs) // 2][1][0]
    cost = multi.fan_out_cost(pairs)
    assert cost["fan_s"] < cost["one_s"] and cost["fan_tokens"] > 0


def test_the_error_parts_of_a_pipeline():
    parts = multi.error_parts(ex.role_runs("openai", "trust"))
    assert set(parts) == {"eps_t", "rho", "eps_e", "eps"}
    assert all(0 <= v <= 1 for v in parts.values())
    kinds = multi.carried_by_kind(ex.role_runs("openai", "trust"))
    assert sum(n for _, n in kinds.values()) == sum(
        r.injected for r in ex.role_runs("openai", "trust")
    )


def test_interleave_runs_agents_round_robin():
    order = multi.interleave([["a1", "a2", "a3"], ["b1"]])
    assert order == [(0, "a1"), (1, "b1"), (0, "a2"), (0, "a3")]


# --- the sweep -------------------------------------------------------------------------------


def test_a_sweep_ranks_the_affected_tickets_by_plan_and_waiting_time():
    s = sweep.make_sweep(ex.customer(), 48, 0)
    assert s == sweep.make_sweep(ex.customer(), 48, 0)
    assert len(s.tickets) == 48 and len(set(s.tickets)) == 48
    near = [t for t, a in s.accounts.items() if a.sku == s.sku and t not in s.expected]
    assert near, "the sweep has near misses: the same product with a board of another batch"
    assert all(a.sku == s.sku for t, a in s.accounts.items() if t in s.expected)
    assert list(s.expected.values()).count("rma") == s.stock == len(s.expected) // 2
    rank = [
        (sweep.PLAN_ORDER.index(s.accounts[t].plan), -s.accounts[t].open_hours) for t in s.expected
    ]
    assert rank == sorted(rank)


def test_the_batch_is_only_in_the_history_and_a_search_for_it_is_not_enough():
    s = sweep.make_sweep(ex.customer(), 96, 0)
    assert all(str(s.batch) not in json.dumps(str(a)) for a in s.accounts.values())
    assert all(str(s.batch) in " ".join(s.histories[t]) for t in s.expected)
    fields = sweep.make_sweep(ex.customer(), 96, 0, "fields")
    assert sweep.code_decisions(fields) == fields.expected
    assert sweep.code_decisions(s) != s.expected  # a replaced board fools the search
    assert sweep.code_decisions(s, "last") == s.expected  # a parser for these phrasings
    assert len(sweep.code_summary(ex.customer())) == 3


def test_the_sweep_verifier_accepts_the_oracle_and_rejects_a_swap():
    customer = ex.customer()
    s = sweep.make_sweep(customer, 24, 1)
    backend = sweep.sweep_backend(customer, s)
    for t, d in s.expected.items():
        backend.create_rma(t) if d == "rma" else backend.escalate(t)
    assert all(sweep.verify_sweep(s, backend).values())
    backend = sweep.sweep_backend(customer, s)
    for t in s.expected:  # every affected ticket an RMA, as a loop that sees one ticket would
        backend.create_rma(t)
    correct = sweep.verify_sweep(s, backend)
    assert sum(not ok for ok in correct.values()) == len(s.expected) - s.stock


def test_the_sweep_tools_page_the_list_and_return_the_history():
    customer = ex.customer()
    s = sweep.make_sweep(customer, 48, 0)
    tools = {t.name: t for t in sweep.sweep_tools(sweep.sweep_backend(customer, s), s)}
    pages = [tools["list_open_tickets"].fn(n) for n in (1, 2, 3)]
    listed = [row["ticket"] for p in pages for row in p["tickets"]]
    assert pages[0]["pages"] == 3 and sorted(listed) == sorted(s.tickets)
    record = tools["get_ticket"].fn(s.tickets[0])
    assert record["history"] and record["product_sku"] == s.accounts[s.tickets[0]].sku


def test_the_per_ticket_loops_run_side_by_side():
    runs = ex.sweep_runs("anthropic", "per_ticket")
    run = runs[0]
    assert not run.responses and len(run.worker_runs) == run.size
    slowest = max(r.latency_s for r in run.sub_responses)
    assert slowest <= run.wall_clock_s < sum(r.latency_s for r in run.sub_responses)


# --- cassettes ------------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ex.PROVIDERS)
def test_every_scenario_replays(provider):
    for variant in ex.VARIANTS:
        assert len(ex.runs(provider, variant)) == ex.TRIALS[variant] * 24
    assert len(ex.screen_runs(provider)) == ex.SCREEN_TRIALS * 8
    assert len(ex.coding_runs(provider)) == ex.CODING_TRIALS * len(MUTANTS)
    for design in deep.DESIGNS:
        runs_ = ex.queue_runs(provider, design)
        assert sum(r.length for r in runs_) == ex.QUEUE_TRIALS * len(deep.LENGTHS) * deep.POOL
    for executor in multi.EXECUTORS:
        roles = ex.role_runs(provider, executor)
        assert len(roles) == 2 * ex.ROLE_TRIALS * 24
        assert not any(r.handoff_right for r in roles if r.injected)
    for design in sweep.DESIGNS:
        sweeps = ex.sweep_runs(provider, design)
        assert len(sweeps) == len(ex.sweeps()) * sweep.TRIALS
        assert all(r.design == design for r in sweeps)
