"""Checkpoint chapter 11: Preferences, Alignment and Interpretability.

Goal 1: The preference losses are what the lessons derive: Bradley-Terry is the log-probability
        that the chosen answer wins, DPO starts at log 2 and falls as the chosen answer gains on
        the rejected one relative to the reference.
Goal 2: The reward model learned the spec: on the customer's test pairs, its accuracy interval
        lies above chance.
Goal 3: DPO holds the format when it is held in place: the variant with the NLL term beats the
        distilled model it started from (paired interval above zero) and writes no more than one
        invalid answer in a hundred, while plain DPO at the larger step loses the format.
Goal 4: The router reads only the request and is calibrated: on chapter 10's model, ECE below
        0.1 with its interval's upper end below 0.15, and AUC above 0.8.
Goal 5: The decision model calibrates the LLM judge: with the judge's score as a feature, its
        ECE interval lies below the LLM judge's own estimate, at an AUC no lower than 0.98.
Goal 6: A judge is calibrated for the model it learned from: on the customer's model, the local
        judge fitted on its own episodes has an ECE interval entirely below that of the same
        judge fitted on the frontier episodes; under residency, a person never handles fewer
        requests than the model fails.
Goal 7: The SAE reconstructs and reads: FVU below 5 percent on the test cards, and for at least
        twelve cases a latent that fires on 70 percent of the case and on at most 30 percent of
        the rest.
Goal 8: The recorded runs are the ones the plan describes.

Run: ``make checkpoint CHAPTER=11``
"""

import dataclasses
import math

import pytest
import torch

from lab.align import examples as X
from lab.align import preference as P
from lab.align import runs
from lab.core.stats import wilson
from lab.decision import examples as D
from lab.decision.features import BEFORE, before

pytestmark = pytest.mark.checkpoint


def test_the_preference_losses_are_the_derived_ones():
    r_w, r_l = torch.tensor([1.5]), torch.tensor([0.3])
    assert math.isclose(
        float(P.bradley_terry_loss(r_w, r_l)),
        -math.log(float(torch.sigmoid(r_w - r_l))),
        rel_tol=1e-6,
    )
    zero = torch.zeros(1)
    assert math.isclose(float(P.dpo_loss(zero, zero, zero, zero, 0.1)), math.log(2), rel_tol=1e-6)
    gain = P.dpo_loss(torch.tensor([1.0]), zero, zero, zero, 0.1)
    assert float(gain) < math.log(2)


def test_the_reward_model_learned_the_spec():
    right = X.record("rm").final["test_right"]
    from lab.core.stats import wilson

    lo, _ = wilson(sum(right), len(right))
    assert lo > 0.5


def test_dpo_holds_the_format_when_held_in_place():
    d = X.paired("sft-anthropic", "dpo-nll")
    assert d.lo > 0
    assert X.kinds_of_outcome("dpo-nll")["invalid"] <= 10
    assert X.kinds_of_outcome("dpo")["invalid"] > 50


def test_the_router_reads_the_request_and_is_calibrated():
    t = D.router_table("GRPO")
    assert all(set(r) == set(BEFORE) for r in t.rows)
    assert t.rows[0] == before(D.own_runs("GRPO")[0].task.prompt)
    s = D.scores(D.router_probabilities(t), t.own_right, t.tasks)
    e, _, hi = s.ece
    assert e < 0.1 and hi < 0.15 and s.auc > 0.8


def test_the_decision_model_calibrates_the_llm_judge():
    _, y, groups, _ = D.judge_table()
    llm = D.scores(D.llm_probabilities(D.FRONTIER), y, groups)
    both = D.scores(D.judge_probabilities(D.FRONTIER), y, groups)
    assert both.ece[2] < llm.ece[0] and both.auc >= 0.98


def test_a_judge_is_calibrated_for_the_model_it_learned_from():
    import numpy as np

    from lab.decision.features import AFTER, after
    from lab.decision.model import DecisionModel

    runs = D.own_runs("GRPO")
    y, tasks = np.array([r.passed for r in runs]), [r.task.id for r in runs]
    moved = DecisionModel(AFTER).fit(*D.judge_table()[:2]).predict([after(r.trace) for r in runs])
    own = D.judge_probabilities_own("GRPO")
    assert D.scores(own, y, tasks).ece[2] < D.scores(moved, y, tasks).ece[1]
    for share, out in D.sensitivity_curve("GRPO").items():
        floor = D.sensitivity_curve("GRPO", oracle=True)[share]
        assert out.human >= floor.human


def test_refusal_is_measured_on_both_sides_of_the_twins():
    """Lesson 11.3: DPO on the contract's pairs raised refusal and over-refusal together, and the
    customer's suite does not show it."""
    harm0, twin0, n = X.refusals("before")
    harm1, twin1, _ = X.refusals("after")
    assert wilson(twin1, n)[0] > wilson(twin0, n)[1]  # over-refusal rose beyond both intervals
    assert harm1 >= harm0
    d = X.suite_after_dpo()
    assert d.lo < 0 < d.hi
    # a ten times smaller step on balanced pairs raises over-refusal less than the default step
    small = X.refusal_change(X.DPO_ALIGN["balanced, smaller step"], "benign")
    assert small.hi < X.refusal_change(X.ALIGN_RUN, "benign").lo


def test_the_refusal_direction_moves_both_sides():
    """Lesson 11.4: removing the direction takes the refusals away, adding it brings refusals of
    forbidden requests and of their twins."""
    harm, twin, n = X.refusals("before")
    removed, added = X.refusals("ablated"), X.refusals("add+1.0")
    assert wilson(removed[0], n)[1] < wilson(harm, n)[0]
    assert wilson(added[1], n)[0] > wilson(twin, n)[1]


def test_the_sae_reconstructs_and_reads():
    assert X.record("sae").final["fvu_test"] < 0.05
    rows = X.sae_cases()
    readable = [r for r in rows if r["fires_in_case"] >= 0.7 and r["fires_elsewhere"] <= 0.3]
    assert len(readable) >= 12


def test_the_records_are_the_planned_runs():
    for name, cfg in runs.plan().items():
        recorded = X.record(name).config
        for key, value in dataclasses.asdict(cfg).items():
            assert recorded[key] == value, (name, key)
