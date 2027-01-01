"""Chapter 16: the drawers of requests, the division of a batch, the gate, the plan on the GPU."""

from __future__ import annotations

import json
import random

import pytest

from lab.evals import examples as E
from lab.evals import stats as S
from lab.improve import episodes as P
from lab.improve import examples as I
from lab.improve import gate as G
from lab.improve import gpu
from lab.improve import tasks as T
from lab.improve.standin import Oracle
from lab.posttrain import teachers


def twin_task():
    return next(t for t in T.dev() if any(x.case == "same-unit" for x in t.tickets))


# --- the drawers ---------------------------------------------------------------------------------


def test_the_sealed_test_is_the_registered_one():
    assert T.register()["fingerprint"] == T.fingerprint()
    sealed = T._sealed()
    assert len(sealed) == T.SEALED == len({t.seed for t in sealed})
    assert {len(t.tickets) for t in sealed} == {3, 6, 10}


def test_no_drawer_shares_a_customer_or_a_sealed_ticket():
    drawers = [T.dev(), *(T.gate(i) for i in range(4)), T._sealed(), E.tasks(), teachers.tasks()]
    for i, a in enumerate(drawers):
        for b in drawers[i + 1 :]:
            assert not {t.seed for t in a} & {t.seed for t in b}
    for t in (*T.dev(), *teachers.tasks()):
        T.check_visible(t)
    with pytest.raises(ValueError):
        T.gate(4)


def test_sealed_and_gate_requests_are_refused_to_a_search():
    for task in (T._sealed()[0], T.gate(0)[0], E.tasks()[0]):
        with pytest.raises(T.SealedError):
            T.check_visible(task)


def test_only_a_registered_candidate_opens_the_sealed_test(tmp_path, monkeypatch):
    with pytest.raises(T.SealedError, match="not registered"):
        T.open_sealed("made up afterwards")
    book = tmp_path / "sealed.json"
    monkeypatch.setattr(T, "REGISTER", book)
    book.write_text(json.dumps({"fingerprint": T.fingerprint(), "candidates": ["a"]}))
    assert len(T.open_sealed("a")) == T.SEALED
    book.write_text(json.dumps({"fingerprint": "another test", "candidates": ["a"]}))
    with pytest.raises(T.SealedError, match="not the one"):
        T.open_sealed("a")


# --- one ticket after the other ------------------------------------------------------------------


@pytest.mark.parametrize("variant", [P.WHOLE, P.SPLIT, P.JOURNAL], ids=lambda v: v.name)
def test_an_agent_that_remembers_solves_every_batch_either_way(variant):
    for task in T.dev(24):
        assert P.play(Oracle(task, forgets=False), task, variant).passed


def test_the_division_loses_the_second_ticket_about_a_unit_and_the_journal_finds_it():
    task = twin_task()
    alone, told = P.play(Oracle(task), task, P.SPLIT), P.play(Oracle(task), task, P.JOURNAL)
    assert not alone.passed and alone.verdict.modes[task.tickets[0].ticket] == "duplicate"
    assert told.passed


def test_each_ticket_gets_a_conversation_of_its_own_on_the_same_backend():
    task = twin_task()
    client = Oracle(task)
    run = P.play(client, task, P.JOURNAL)
    assert len(client.requests) == len(task.tickets)
    assert all(sum(x.ticket in r.split("Already")[0] for x in task.tickets) == 1
               for r in client.requests)  # fmt: skip
    assert "Already done" not in client.requests[0]
    assert sorted(run.writes) == sorted(task.expected)


def test_an_addition_to_a_workflow_reaches_the_model():
    v = P.Variant("x", rules=(("rma", "Read twice."),))
    assert v.workflows(1)["rma"].endswith("Read twice.")
    assert "Read twice." not in v.workflows(1)["visit"]
    assert P.WHOLE.workflows(1) is None


def test_evaluate_counts_a_broken_episode_apart():
    tasks = T.dev(4)

    def make(seed):
        if seed == 2:
            raise ConnectionError("gone")
        return Oracle(tasks[(seed - 1) % 4], forgets=False)

    body = P.evaluate(make, tasks, P.JOURNAL, trials=2, workers=4, progress=lambda _: None)
    assert body["passed"] == len(body["episodes"]) == 7 and len(body["errors"]) == 1
    assert {len(v) for v in P.outcomes(body).values()} == {1, 2}
    json.dumps(body)


# --- the gate ------------------------------------------------------------------------------------


def coin(rng, rates, trials=8):
    return {str(i): [rng.random() < p for _ in range(trials)] for i, p in enumerate(rates)}


def test_the_allowances_add_up_to_alpha():
    spent = [G.allowance(k, 0.05) for k in range(1, 20_000)]
    assert 0.0499 < sum(spent) < 0.05 and spent[0] > spent[1] > spent[2]


def test_twenty_equal_candidates_rarely_pass_and_a_better_one_does():
    rng = random.Random(0)
    wrong = found = 0
    for _ in range(300):
        rates = [rng.betavariate(0.5, 1.4) for _ in range(T.GATE_SIZE)]
        old, gate = coin(rng, rates), G.Gate()
        wrong += any(gate.ask(f"equal {k}", coin(rng, rates), old) for k in range(20))
        better = [min(1.0, p + 0.15) for p in rates]
        found += G.Gate(attempts=10).ask("better", coin(rng, better), old)
    assert wrong <= 0.075 * 300  # 5 percent allowed, and 300 draws scatter
    assert found > 0.95 * 300


def test_a_yes_retires_the_set_and_a_no_does_not():
    gate = G.Gate()
    old = {str(i): [i % 2 == 0] for i in range(150)}
    assert not gate.ask("the same", old, old) and gate.used == 0
    assert gate.ask("all solved", dict.fromkeys(old, [True]), old) and gate.used == 1
    with pytest.raises(ValueError):
        gate.ask("other requests", {"z": [True]}, old)


# --- the plan ------------------------------------------------------------------------------------


def test_every_part_of_the_probe_is_known():
    assert set(gpu.parts()) == {"environment", "checkpoint", *gpu.PROBE, *gpu.SUITE}
    assert [v.name for v in gpu.PROBE.values()] == ["whole", "split", "journal"]
    assert all(gpu.part_seconds(p) > 600 for p in gpu.parts())


# --- what the lessons read -----------------------------------------------------------------------


def test_the_tickets_explain_the_batches():
    for n in I.SIZES:
        right = sum(I.right_by_batch(n).values(), [])
        solved = sum((v for t, v in I.batches().items() if I.size_of(t) == n), [])
        assert abs((sum(right) / len(right)) ** n - sum(solved) / len(solved)) < 0.02
    counts = I.missing_actions()
    assert counts["missing"] >= counts["opened"] > counts["noted"] > counts["claimed"] > 0


def test_the_two_parts_of_the_scatter_add_up():
    between, within = I.parts_of_variance({"a": [True] * 4, "b": [False] * 4})
    assert within == 0 and between == pytest.approx(0.5)


def test_the_record_shows_the_first_return_in_the_history_of_the_second_ticket():
    task = twin_task()
    client = Oracle(task, forgets=False)
    run = P.play(client, task, P.RECORD)
    second = next(x for x in task.tickets if x.case == "same-unit-twin")
    looked = next(b.content for m in run.messages for b in m.content
                  if getattr(b, "content", "") and f'"ticket": "{second.ticket}"' in str(b.content))  # fmt: skip
    assert run.passed and f"issued for serial {second.account.serial}" in looked
    assert "Already done" not in "".join(client.requests)


def test_the_probe_recorded_every_episode():
    for name in ("whole", "split", "journal"):
        assert (
            sum(map(len, I.probe(name).values())) == 1200 and not I.gpu(f"probe-{name}")["errors"]
        )
    gain = S.paired_bootstrap(I.probe("split"), I.probe("whole"))
    assert gain[1] > 0.3
    both = sum(I.probe("journal", shared=True).values(), [])
    assert sum(both) < 0.05 * len(both)
