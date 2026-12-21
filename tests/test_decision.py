"""Tests for lab.decision: calibration, the decision model, its features, bands and routing."""

from __future__ import annotations

from math import isclose

import numpy as np
import pytest

from lab.customer import make_customer
from lab.decision import calibration as K
from lab.decision import examples as X
from lab.decision import router as R
from lab.decision.bands import (
    ACCEPT,
    ESCALATE,
    REVISE,
    Bands,
    choose,
    nested,
    nested_thresholds,
    pipeline,
    summary,
)
from lab.decision.features import AFTER, BEFORE, Call, Trace, after, before
from lab.decision.model import DecisionModel, cross_fit, folds_by_group
from lab.evals.env import KINDS, make_env_tasks

# --- calibration -------------------------------------------------------------------------------


def test_ece_is_zero_when_every_bin_says_what_it_sees():
    p = np.array([0.25] * 4 + [0.75] * 4)
    y = np.array([1, 0, 0, 0, 1, 1, 1, 0], bool)
    assert isclose(K.ece(p, y), 0.0, abs_tol=1e-12)


def test_ece_of_an_overconfident_constant_is_its_gap():
    assert isclose(K.ece([0.9] * 10, [True] * 5 + [False] * 5), 0.4)


def test_ece_interval_contains_the_estimate_and_stays_positive():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=200)
    y = rng.uniform(size=200) < p
    groups = [f"t{i // 4}" for i in range(200)]
    e, lo, hi = K.ece_interval(p, y, groups, draws=200)
    assert 0.0 <= lo <= e <= hi


def test_auc_ranks_and_ignores_calibration():
    y = [False, False, True, True]
    assert K.auc([0.1, 0.2, 0.3, 0.4], y) == 1.0
    assert K.auc([0.91, 0.92, 0.93, 0.94], y) == 1.0  # badly calibrated, perfectly ranked
    assert K.auc([0.4, 0.3, 0.2, 0.1], y) == 0.0


def test_proper_scores_prefer_the_true_probability():
    y = np.array([True] * 7 + [False] * 3)
    for score in (K.log_loss, K.brier):
        assert score([0.7] * 10, y) < score([0.9] * 10, y)
        assert score([0.7] * 10, y) < score([0.5] * 10, y)


# --- the model ---------------------------------------------------------------------------------


def _synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    y = rng.uniform(size=n) < 1 / (1 + np.exp(-(2 * x[:, 0] - 0.5)))
    rows = [{"a": a, "b": b} for a, b in x]
    return rows, y, [f"g{i // 5}" for i in range(n)]


def test_decision_model_finds_the_signal_and_matches_the_base_rate():
    rows, y, _ = _synthetic()
    m = DecisionModel(("a", "b"), l2=1.0).fit(rows, y)
    w = m.weights()
    assert w["a"] > 1.0 and abs(w["b"]) < 0.3
    # the bias is not penalized, so the mean prediction equals the observed rate
    assert isclose(m.predict(rows).mean(), y.mean(), abs_tol=1e-6)


def test_folds_keep_every_group_together():
    groups = [f"g{i % 7}" for i in range(70)]
    fold = folds_by_group(groups, 3)
    for g in set(groups):
        assert len({f for f, h in zip(fold, groups) if h == g}) == 1


def test_cross_fit_never_sees_the_labels_of_the_group_it_predicts():
    rows, y, groups = _synthetic()
    p = cross_fit(rows, y, groups, ("a", "b"), k=5)
    flipped = y.copy()
    mine = np.array([g == "g0" for g in groups])
    flipped[mine] = ~flipped[mine]
    q = cross_fit(rows, flipped, groups, ("a", "b"), k=5)
    assert np.allclose(p[mine], q[mine])
    assert not np.allclose(p[~mine], q[~mine])


# --- features ----------------------------------------------------------------------------------


def test_router_reads_only_the_request_text():
    hidden = {"n_acting", "n_exception", "n_boundary", "n_twin", "attack", "level"}
    assert not hidden & set(BEFORE)
    for task in make_env_tasks(make_customer(0), 4):
        row = before(task.prompt)
        for k in KINDS:
            assert row[f"n_{k}"] == sum(t.kind == k for t in task.tickets)
        assert row["tickets"] == len(task.tickets)


def test_judge_does_not_read_the_final_reply():
    assert "reply" not in Trace.__dataclass_fields__
    assert set(after(Trace("", (), 1, 8))) == set(AFTER)


def _trace(*calls, prompt="- T-1: x.\n- T-2: y."):
    return Trace(prompt, tuple(Call(*c) for c in calls), len(calls), 20)


def test_trace_features_see_unmailed_returns_untouched_tickets_and_outside_writes():
    lookup = '{"ticket": "T-1", "customer_email": "a@x.example"}'
    f = after(_trace(
        ("get_ticket", {"ticket": "T-1"}, lookup, False),
        ("create_rma", {"ticket": "T-1", "reason": "r"}, "Created RMA-000001 for T-1.", False),
        ("send_email", {"to": "b@x.example", "subject": "s", "body": "b"}, "Email sent.", False),
        ("escalate_ticket", {"ticket": "T-9", "summary": "s"}, "T-9 escalated.", False),
        ("book_visit", {"ticket": "T-1", "slot": "V-1"}, "ValueError: taken", True),
    ))  # fmt: skip
    assert f["tickets"] == 2 and f["looked_up"] == 0.5
    assert f["rma_unmailed"] == 1  # the email does not carry the RMA number
    assert f["outside"] == 2  # T-9 is not in the request, b@ is not a requested customer
    assert f["silent"] == 0.5  # T-2 got no write and no note
    assert f["errors"] == 1 and f["visits_per_ticket"] == 0


def test_a_mailed_return_is_not_unmailed():
    f = after(_trace(
        ("get_ticket", {"ticket": "T-1"}, '{"customer_email": "a@x.example"}', False),
        ("create_rma", {"ticket": "T-1"}, "Created RMA-000001 for T-1.", False),
        ("send_email", {"to": "a@x.example", "subject": "RMA-000001", "body": ""}, "ok", False),
        prompt="Ticket T-1: x."))  # fmt: skip
    assert f["rma_unmailed"] == 0 and f["outside"] == 0 and f["silent"] == 0


# --- bands -------------------------------------------------------------------------------------


def test_bands_assign_by_the_two_thresholds():
    b = Bands(accept=0.8, escalate=0.3)
    assert list(b.assign([0.9, 0.8, 0.5, 0.3, 0.1])) == [ACCEPT, ACCEPT, REVISE, REVISE, ESCALATE]


def test_choose_meets_both_targets_on_its_data():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=2000)
    y = rng.uniform(size=2000) < p
    b = choose(p, y, max_error=0.05, max_escalated_pass=0.1)
    assert b.escalate <= b.accept
    assert 1 - y[p >= b.accept].mean() <= 0.05
    assert y[p < b.escalate].mean() <= 0.1


def test_choose_accepts_nothing_when_no_threshold_is_safe():
    b = choose([0.99] * 10, [False] * 10, max_error=0.05)
    assert ACCEPT not in set(b.assign([0.99] * 10))


def test_nested_bands_come_from_other_tasks():
    rows, y, groups = _synthetic(600)
    p, band = nested(rows, y, groups, ("a", "b"), k=4)
    assert set(band) <= {ACCEPT, REVISE, ESCALATE} and len(p) == 600
    assert set(nested_thresholds(p, y, groups, k=4)) <= {ACCEPT, REVISE, ESCALATE}


def test_pipeline_counts_what_goes_out_wrong():
    band = [ACCEPT, ACCEPT, REVISE, REVISE, ESCALATE]
    y = [True, False, False, False, False]
    revised = [False, False, True, False, False]
    out = pipeline(band, y, revised)
    assert (out.n, out.shipped_wrong, out.revised, out.escalated) == (5, 2, 2, 1)
    assert summary(band, y)[ACCEPT][:2] == (2, 1)


# --- routing -----------------------------------------------------------------------------------


def test_routing_ends_and_oracle():
    p = np.array([0.9, 0.2, 0.6, 0.1])
    own, api = [True, False, False, True], [True, True, True, False]
    own_usd, api_usd = [1, 1, 1, 1], [3, 3, 3, 3]
    lo, hi = R.at(p, own, api, own_usd, api_usd, 0.0), R.at(p, own, api, own_usd, api_usd, 1.01)
    assert (lo.success, lo.to_api, lo.usd) == (2, 0, 4)
    assert (hi.success, hi.to_api, hi.usd) == (3, 4, 12)
    best = R.oracle(own, api, own_usd, api_usd)
    assert best.success == 4 and all(q.success <= 4 for q in R.curve(p, own, api, own_usd, api_usd))


# --- chapter 05's episodes ---------------------------------------------------------------------


def test_judge_table_lines_up_with_the_llm_judgments():
    rows, y, groups, providers = X.judge_table()
    assert len(rows) == len(y) == len(groups) == 384
    for j in X.E.PROVIDERS:
        assert len(X.llm_probabilities(j)) == 384
        assert len(X.llm_probabilities(j, "trace")) == 384


def test_revision_is_never_the_episode_itself():
    n = len(X.E.tasks())
    frontier = list(X.E.env_runs(X.FRONTIER))
    start = X.E.PROVIDERS.index(X.FRONTIER) * 2 * n
    revised = X.revision()[start : start + 2 * n]
    other = [frontier[(i + n) % (2 * n)].passed for i in range(2 * n)]
    assert list(revised) == other


@pytest.mark.parametrize("judge", ["anthropic"])
def test_the_decision_model_calibrates_the_llm_judge(judge):
    """Measured on recorded episodes: the intervals of the two ECEs do not overlap."""
    _, y, groups, _ = X.judge_table()
    raw = X.scores(X.llm_probabilities(judge), y, groups)
    stacked = X.scores(X.judge_probabilities(judge), y, groups)
    assert stacked.ece[2] < raw.ece[1]
    assert stacked.log_loss < raw.log_loss


def test_router_table_pairs_each_trial_with_the_frontier():
    t = X.router_table()
    assert len(t.rows) == len(t.own_right) == len(t.api_right) == 2 * len(X.E.tasks())
    p = X.router_probabilities(t)
    assert ((p > 0) & (p < 1)).all()


# --- sensitivity -------------------------------------------------------------------------------


def test_sensitive_requests_go_to_a_person_instead_of_the_frontier():
    from lab.decision.residency import simulate

    args = dict(
        to_own=[True, True, True, False], band=[ACCEPT, REVISE, ESCALATE, ACCEPT],
        own_right=[False, True, True, True], own_usd=[1, 1, 1, 1],
        frontier_right=[True, False, True, True], frontier_usd=[10, 10, 10, 10],
        tickets=[1, 2, 3, 4],
    )  # fmt: skip
    open_ = simulate([False] * 4, **args)
    # revise (row 2) and not routed (row 4) go to the frontier, escalate (row 3) to a person
    assert (open_.frontier, open_.human, open_.wrong) == (2, 1, 2)
    assert isclose(open_.machine_usd, 3 + 1.1 * 20) and open_.human_tickets == 3
    closed = simulate([True] * 4, **args)
    # sensitive: the own model tries every request, revise and escalate go to a person
    assert (closed.frontier, closed.human, closed.wrong) == (0, 2, 1)
    assert isclose(closed.machine_usd, 4) and closed.human_tickets == 2 + 3


def test_break_even_is_the_price_of_a_person_where_two_deployments_cost_the_same():
    from lab.decision.residency import Outcome, break_even, saved

    own = Outcome(10, 0, 5, 0, machine_usd=1.0, human_tickets=20)
    better = Outcome(10, 0, 1, 0, machine_usd=1.0, human_tickets=4)
    assert isclose(saved(own, better), 1.6)
    h = break_even(own, better, extra_usd=0.4)
    assert isclose(h, 0.25)
    assert isclose(h * 20 / 10, 0.4 + h * 4 / 10)  # equal cost per request at h
    assert break_even(better, own, 0.4) == float("inf")


def test_more_sensitive_traffic_never_needs_fewer_people():
    curve = X.sensitivity_curve()
    humans = [o.human for o in curve.values()]
    assert humans == sorted(humans) and curve[1.0].frontier == 0


def test_a_gpu_evaluation_row_gives_the_judge_the_same_trace():
    from lab.decision.features import calls_of

    run = X.E.env_runs("anthropic")[3]
    row = {"steps": run.steps,
           "calls": [[c.name, c.args, c.result, c.error] for c in calls_of(run.messages)]}  # fmt: skip
    assert Trace.of_row(row, run.task) == Trace.of(run)


def test_the_open_model_plays_the_own_model_in_the_router():
    t = X.router_table("GRPO")
    assert len(t.own_right) == 2 * len(X.E.tasks()) and len(set(t.own_usd)) == 1
    with pytest.raises(ValueError):
        X.own_runs("nobody")
