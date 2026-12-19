"""Chapter 10: nothing the lab trains on is part of a test set.

Two test sets: the card test set (``cards.eval_cards``, fresh tickets of the course's customer)
and the 64 requests of chapter 05 (``evals.examples.tasks``), on which the open model of lesson
10.12 is measured. Training data: oracle cards, the stream of reinforcement learning, the
teachers' episodes (``teachers``) with their cards, and the tasks of GRPO on the GPU."""

from __future__ import annotations

import itertools
import json

import pytest

from lab.core.config import FIXTURES_DIR
from lab.evals import examples as E
from lab.posttrain import agent as A
from lab.posttrain import cards as C
from lab.posttrain import teachers
from lab.posttrain import train as T


@pytest.fixture(scope="module")
def eval_prompts():
    return C.eval_prompts()


def test_the_card_test_set_holds_each_card_once():
    cards = C.eval_cards()
    assert len(cards) == C.EVAL_CARDS == len({c.prompt for c in cards})
    assert {c.id.split("-")[0] for c in cards} == {f"eval{C.EVAL_SEED}"}


def test_training_cards_never_read_like_a_test_card(eval_prompts):
    sources = {
        "oracle": C.generate(list(C.TRAIN_SEEDS), 3000),
        "stream": list(itertools.islice(C.stream(list(C.TRAIN_SEEDS), seed=1), 5000)),
        **{f"teacher {p}": [d.card for d in C.demos(p)] for p in E.PROVIDERS},
    }
    for name, cards in sources.items():
        assert cards, name
        assert not {c.prompt for c in cards} & C.held_out(), name
    assert eval_prompts <= C.held_out()
    assert not eval_prompts & {c.prompt for c in C.val_cards()}


def test_the_course_customer_is_never_training_data():
    with pytest.raises(C.LeakError):
        C.generate([C.EVAL_SEED, 1], 5)
    with pytest.raises(C.LeakError):
        next(C.stream([1, 2], prefix="eval"))
    for task in E.tasks():
        with pytest.raises(teachers.LeakError):
            teachers.check_train(task)


def test_teacher_episodes_are_of_other_customers_and_of_no_test_request():
    tasks = teachers.tasks()
    assert len(tasks) == teachers.TASKS and len({t.seed for t in tasks}) > 100
    for p in E.PROVIDERS:
        runs = teachers.runs(p)
        assert [r.task.id for r in runs] == [t.id for t in tasks]
        for r in runs:
            assert teachers.check_train(r.task) is r.task


def test_the_tasks_of_grpo_on_the_gpu_are_trainable():
    pool = A.train_tasks(400)
    assert len(pool) > 350
    for task, seed in pool:
        assert seed == task.seed != C.EVAL_SEED
        teachers.check_train(task)


def test_every_record_was_measured_on_this_test_set_and_taught_by_these_teachers():
    want = T.split()
    for path in sorted(FIXTURES_DIR.glob("10/*.json")):
        body = json.loads(path.read_text())
        if body.get("kind") in ("training run", "merges of recorded models"):
            assert body.get("split") == want, f"{path.name} is stale: train it again"


def test_every_gpu_run_was_taught_by_these_teachers_and_measured_on_the_suite():
    from lab.posttrain import examples as X

    want = {"teachers": teachers.fingerprint(), "eval_tasks": [t.id for t in E.tasks()]}
    for stage, runs in X.STAGES.items():
        for name in runs:
            _check_lineage(X, want, stage, name)
        trials = {(e["task"], e["trial"]) for e in X.open_episodes(stage)}
        assert len(trials) == len(X.open_episodes(stage)), f"{stage}: a trial was recorded twice"


def _check_lineage(X, want, stage, name):
    chain = []
    while name:  # the evaluation, then the run that trained its model, back to the base
        body = json.loads((X.GPU_DIR / name / "train.json").read_text())
        assert body.get("split") == want, f"{name} is stale: run it again"
        chain.append(name)
        name = body.get("init_run", "")
    # the evaluation measured the stage it names: trained by its runs and the stages before it
    stages = list(X.STAGES)[: list(X.STAGES).index(stage) + 1]
    lineage = [run for s in stages for run in X.TRAINING.get(s, ())]
    assert chain[1:] == lineage[::-1], (stage, chain)
