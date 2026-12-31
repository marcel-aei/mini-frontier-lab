"""Checkpoint chapter 15: Platform on Kubernetes.

Goal 1: The cluster stays in the EU and costs nothing in GPUs while nobody needs one: an order
        outside the EU is refused before it is sent, whatever the region is called, and the GPU
        group starts from zero nodes.
Goal 2: A batch never reaches the API, in any combination of working and broken places, neither by
        the rule nor through the real gateway; chat and tickets always have a second place to go.
Goal 3: The cold start is explained: the recorded stages add up to the measured time, and a node
        that is kept starts the engine at least twice as fast as an empty group.
Goal 4: The night's job runs unattended: three recorded nights, every batch answered, the GPU node
        gone afterwards, and the bill calculated before is right within 10 percent.
Goal 5: The alarms tell an outage from a bad minute: everything failing wakes somebody within ten
        minutes, one slow answer wakes nobody. The canary's size finds the worse model in at least
        three of four attempts.
Goal 6: A new version costs no request: with a pause before the engine stops, none of the recorded
        requests is lost, without one some are.
Goal 7: An outage of the API goes unnoticed: with the API gone for three minutes under load, the chat
        and the tickets keep their objectives. The gateway before the drill did not manage that.
Goal 8: Dollars per million tokens at the objective: the platform keeps every objective at 32 times
        the load and is cheaper there than the API with every class priced; at the customer's own
        load it is dearer. The bill is split without a rest.

Run: ``make checkpoint CHAPTER=15``
"""

from itertools import combinations

import numpy as np
import pytest

from lab.infer import examples as X
from lab.infer.costs import night_seconds, peak_hour
from lab.ops import budget, canary, cluster, costs, examples, routes
from lab.ops.fakes import Door, Place
from lab.serve import traffic
from lab.serve.examples import OBJECTIVES
from lab.serve.slo import check

pytestmark = pytest.mark.checkpoint


def test_goal1_the_cluster_stays_in_the_eu():
    assert cluster.check(cluster.ClusterSpec()) == []
    for region in ("eu-north2", "us-central1"):  # Iceland is not in the EU
        assert cluster.check(cluster.ClusterSpec(region=region))
    gpu = [g for g in cluster.ClusterSpec().groups if g.gpu]
    assert gpu and all(g.least == 0 for g in gpu)


def test_goal2_a_batch_never_reaches_the_api():
    places = (routes.OWN, routes.API)
    for up in (set(c) for n in range(3) for c in combinations(places, n)):
        for left in (None, 0.0, 3600.0):
            assert routes.route("batch", up, left).to != routes.API
        if up:
            assert {routes.route(c, up).to for c in ("chat", "agent")} <= up


@pytest.mark.parametrize("own_is_there", [True, False])
def test_goal2_nor_through_the_gateway(own_is_there):
    own, api = Place("own") if own_is_there else None, Place("api")
    door = Door(own, api)
    try:
        for i in range(20):
            door.ask(f"batch {i}", "batch", left=3600)
            door.ask(f"chat {i}", "chat", clean=True)
        assert api.seen and not any(p.startswith("batch") for p in api.seen)
    finally:
        for server in (door, api, *([own] if own else [])):
            server.close()


def test_goal3_the_cold_start_is_explained():
    nothing, kept = examples.started("nothing"), examples.started("image")
    for s in nothing + kept:
        assert sum(s["stages"].values()) == pytest.approx(s["seconds"], abs=2)
    assert min(s["seconds"] for s in nothing) > 2 * max(s["seconds"] for s in kept)


def test_goal4_the_night_runs_by_itself():
    nights = examples.nights()
    assert len(nights) == 3 and all(n["done"] == n["batches"] > 0 for n in nights)
    planned = costs.night(night_seconds("l40s")).paid_seconds
    for n in nights:
        assert n["empty"] > 0
        assert planned == pytest.approx(n["start"] + n["work"] + n["empty"], rel=0.10)


def test_goal5_an_outage_wakes_somebody_and_a_slow_answer_does_not():
    month = budget.expected_month()
    waking = [a for a in budget.ALARMS if a.wakes]
    begin = 24 * 60 + 10 * 60  # Tuesday at ten
    down, slow = np.zeros_like(month), np.zeros_like(month)
    down[begin : begin + 60], slow[begin] = month[begin : begin + 60], 1
    rang = [budget.rings(down, month, 0.99, a, since=begin) for a in waking]
    assert min(t for t in rang if t is not None) - begin < 10
    assert all(budget.rings(slow, month, 0.99, a, at_least=2) is None for a in waking)


def test_goal5_the_canary_is_large_enough():
    old, new = (np.array([e["stopped"] == "max_steps" for e in X.episodes(f)], float)
                for f in ("bf16", "int4-gptq"))  # fmt: skip
    n = canary.needed(old.mean(), new.mean())
    assert canary.found(old, new, n, bad=True, repeats=1000) >= 750
    assert canary.found(old, old, n, bad=True, repeats=1000) <= 100


def test_goal6_a_rollout_loses_nothing():
    lost = {d: sum(x["status"] != 200 for x in examples.rollout(d)["requests"])
            for d in (True, False)}  # fmt: skip
    assert lost[True] == 0 < lost[False]


def test_goal7_an_outage_of_the_api_goes_unnoticed():
    def kept(w):
        report = check(examples.served(w), OBJECTIVES)
        return all(report[c].holds(OBJECTIVES[c].quantile) for c in ("chat", "agent"))

    assert all(kept(w) for w in examples.drilled("api"))
    assert not any(kept(w) for w in examples.drilled("api", examples.DRILL_BEFORE))


def test_goal8_dollars_per_million_tokens_at_the_objective():
    report = check(examples.answered(32), OBJECTIVES)
    assert all(c.holds(OBJECTIVES[name].quantile) for name, c in report.items())
    use, hour = costs.teams(traffic.day()), peak_hour()
    api = hour.api_usd / hour.reply_tokens * 1e6
    assert costs.usd_per_million(use, 32) < api < costs.usd_per_million(use, 1)
    bill = costs.platform_usd(use.values())
    for split in (costs.by_tokens, costs.by_cause):
        assert sum(split(use).values()) == pytest.approx(bill)
