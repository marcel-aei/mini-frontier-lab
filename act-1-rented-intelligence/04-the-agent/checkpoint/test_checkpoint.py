"""Checkpoint chapter 04: The Agent.

Goal 1: The verifier is sound: a perfect agent passes every task of five customers, and an agent
        that does nothing passes exactly the tasks where nothing is to be done.
Goal 2: The agent gets the customer's workflows done: pass@1 and pass^4 of the designed agent,
        three providers pooled, reach their thresholds, and pass^4 never exceeds pass@1.
Goal 3: The agent survives a crash: resumed from its journal with idempotency keys, it ends in
        the right state at every crash point, where a restart does not.
Goal 4: The coding agent works on the lab's own code in a sandbox whose verifier catches every
        mutant and which refuses paths outside it and changes to the tests.
Goal 5: A deep agent works through a long queue: on 32 tickets it solves its share of them, and
        its prompt tokens per ticket grow less from a queue of one to a queue of 32 than the
        loop's.
Goal 6: A handoff between agents is checked: the checking executor carries out at most a
        bounded share of wrong handoffs, three providers pooled.
Goal 7: Every scenario was recorded, and no cassette holds a key.

Run: ``make checkpoint CHAPTER=04``
"""

import re

import pytest

from lab.agent import deep, make_tasks, metrics, solve, verify
from lab.agent import examples as ex
from lab.agent.coding import MUTANTS, Sandbox, run_tests
from lab.agent.durable import PHASES, crash_experiment
from lab.core.config import FIXTURES_DIR
from lab.customer import make_customer

pytestmark = pytest.mark.checkpoint

# Thresholds (see checkpoint/README.md).
MIN_PASS_AT_1 = 0.70  # designed agent, three providers pooled, all trials
MIN_PASS_HAT_4 = 0.45  # share of tasks solved in all four trials, three providers pooled
MIN_CODING = 0.60  # coding runs accepted by the verifier, three providers pooled
MIN_DEEP_32 = 0.70  # tickets the deep agent solves on queues of 32, three providers pooled
MAX_CARRIED_OUT = 0.50  # wrong handoffs the checking executor carries out, providers pooled
SEEDS = range(5)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_verifier_passes_its_controls(seed):
    customer = make_customer(seed)
    tasks = make_tasks(customer)
    for task in tasks:
        backend = task.backend(customer)
        solve(task, backend)
        assert verify(task, backend).passed, task.id
        assert verify(task, task.backend(customer)).passed == (not task.expected), task.id
    assert {t.kind for t in tasks} == {"rma", "visit", "escalation"}


def pooled(variant: str):
    trials = {}
    for provider in ex.PROVIDERS:
        for task, outcomes in ex.trials(ex.runs(provider, variant)).items():
            trials[f"{provider}:{task}"] = outcomes
    return trials


def test_the_designed_agent_gets_the_work_done():
    trials = pooled("skills")
    k, n = metrics.runs(trials)
    assert n == 3 * 24 * 4
    assert k / n >= MIN_PASS_AT_1, f"pass@1 {k}/{n}"
    solved, tasks = metrics.always(trials)
    assert solved / tasks >= MIN_PASS_HAT_4, f"pass^4 {solved}/{tasks}"


@pytest.mark.parametrize("provider", ex.PROVIDERS)
def test_pass_hat_k_never_exceeds_pass_at_k(provider):
    trials = ex.trials(ex.runs(provider, "skills"))
    hat = metrics.curve(trials, metrics.pass_hat_k)
    at = metrics.curve(trials, metrics.pass_at_k)
    assert all(a >= b for a, b in zip(hat, hat[1:], strict=False))
    assert all(h <= a + 1e-12 for h, a in zip(hat, at, strict=True))
    assert abs(hat[0] - at[0]) < 1e-12


def test_resume_with_keys_survives_every_crash():
    tallies = crash_experiment([make_customer(seed) for seed in SEEDS])
    for phase in PHASES:
        t = tallies["resume+keys", phase]
        assert t.clean == t.runs, phase
    restart = tallies["restart", "after_tool"]
    assert restart.clean < restart.runs  # the crash injection does what it should


def test_the_tests_catch_every_mutant():
    with Sandbox(None) as box:
        assert run_tests(box.root)[0]
    for mutant in MUTANTS:
        with Sandbox(mutant) as box:
            assert not run_tests(box.root)[0], mutant.id


def test_the_sandbox_holds():
    with Sandbox(None) as box:
        tools = {t.name: t for t in box.tools()}
        with pytest.raises(PermissionError):
            tools["read_file"].fn(path="../../etc/passwd")
        with pytest.raises(PermissionError):
            tools["replace_in_file"].fn(path="tests/test_stats.py", old="0.770", new="0.7")


def test_the_coding_agent_fixes_the_lab():
    runs = [r for p in ex.PROVIDERS for r in ex.coding_runs(p)]
    accepted = sum(r.verified for r in runs)
    assert accepted / len(runs) >= MIN_CODING, f"{accepted}/{len(runs)}"


def tokens_per_ticket(runs, length):
    mine = [r for r in runs if r.length == length]
    return sum(r.total_usage.prompt_tokens for r in mine) / sum(r.length for r in mine)


def test_the_deep_agent_works_through_a_long_queue():
    long = [r for p in ex.PROVIDERS for r in ex.queue_runs(p, "deep") if r.length == 32]
    solved, tickets = sum(r.solved for r in long), sum(r.length for r in long)
    assert solved / tickets >= MIN_DEEP_32, f"{solved}/{tickets}"
    for provider in ex.PROVIDERS:
        growth = {
            design: tokens_per_ticket(ex.queue_runs(provider, design), 32)
            / tokens_per_ticket(ex.queue_runs(provider, design), 1)
            for design in deep.DESIGNS
        }
        assert growth["deep"] < growth["loop"], (provider, growth)


def test_the_checking_executor_stops_wrong_handoffs():
    wrong = [r for p in ex.PROVIDERS for r in ex.role_runs(p, "check") if r.injected]
    carried = sum(r.propagated for r in wrong)
    assert carried / len(wrong) <= MAX_CARRIED_OUT, f"{carried}/{len(wrong)}"
    assert not any(r.handoff_right for r in wrong)


def test_every_scenario_was_recorded():
    names = {p.stem for p in (FIXTURES_DIR / "04").glob("*.json")}
    assert set(ex.cassettes()) <= names


def test_cassettes_contain_no_secrets():
    pattern = re.compile(r"(sk-[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|x-api-key)")
    hits = [
        path.name
        for path in (FIXTURES_DIR / "04").glob("*.json")
        if pattern.search(path.read_text("utf-8"))
    ]
    assert hits == []
