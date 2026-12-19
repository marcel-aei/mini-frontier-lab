"""Checkpoint chapter 09: Pretraining.

Goal 1: The optimizer orthogonalizes: five Newton-Schulz steps put every singular value of a
        skewed gradient into a band around one, and in the recorded sweep Muon at its best rate
        beats AdamW at its best rate by more than the seed noise, with both optima inside
        their sweeps.
Goal 2: Every ablation is reported with its paired interval and the seed noise: two seeds per
        architecture, and a claimed gain or loss lies beyond the seed noise in both seeds.
Goal 3: The scaling fit has valleys: each budget's parabola opens upwards with its minimum
        inside the sizes tried, the best size grows with compute, and the exponent is
        between 0.3 and 1.
Goal 4: Mid-training works where the base model fails: beyond its trained length the base
        model's loss rises, the continued models' loss does not.
Goal 5: CORE is computed as nanochat computes it: on GPT-2, at most two of 22 tasks miss
        nanochat's accuracy by more than their 95 percent (Wilson) interval.
Goal 6: The chapter's number is computed from the main run's recorded CORE and machine hours, at the
        same price as nanochat's entry.
Goal 7: The recorded runs are the ones the code trains: their first steps replay.

Run: ``make checkpoint CHAPTER=09``
"""

import numpy as np
import pytest
import torch

from lab.core.stats import wilson
from lab.pretrain import core, gpu, muon, runs, scaling
from lab.pretrain import examples as ex
from lab.pretrain import train as T
from lab.pretrain.data import RUNS_DIR, replay_data

pytestmark = pytest.mark.checkpoint


def test_muon_orthogonalizes_and_wins_at_its_own_best_rate():
    torch.manual_seed(0)
    g = torch.randn(512, 128) @ torch.diag(torch.logspace(0, -2, 128))
    s = torch.linalg.svdvals(muon.newton_schulz(g).float())
    assert float(s.min()) > 0.6 and float(s.max()) < 1.25
    sweep = ex.optimizer_sweep()
    for rows in sweep.values():
        lrs = [lr for lr, _ in rows]
        best_lr, _ = ex.best(rows)
        assert lrs[0] < best_lr < lrs[-1]  # an optimum, not an edge
    gain = ex.paired(ex.best(sweep["Muon"])[1], ex.best(sweep["AdamW"])[1])
    noise = ex.paired(ex.record("base-s1"), ex.record("base-s0"))
    assert gain.high < -abs(noise.diff)


def test_every_ablation_has_two_seeds_and_clears_the_seed_noise():
    noise = abs(ex.paired(ex.record("base-s1"), ex.record("base-s0")).diff)
    for seed in (0, 1):  # MLA: worse in both seeds by more than the dense seed noise
        d = ex.paired(ex.record(f"attn-mla-s{seed}"), ex.record(f"base-s{seed}"))
        assert d.clear and d.diff > noise
    # the mixture's seeds spread more than the dense ones (0.021 against 0.009): three seeds,
    # better in each, and the interval of the mean over seeds excludes zero
    for seed in (0, 1, 2):
        assert ex.paired(ex.record(f"moe-s{seed}"), ex.record(f"base-s{seed}")).diff < 0
    assert ex.across_seeds("moe", "base")[2] < 0
    for seed in (0, 1):  # GQA: inside the noise, reported as such
        d = ex.paired(ex.record(f"attn-gqa-s{seed}"), ex.record(f"base-s{seed}"))
        assert abs(d.diff) < noise


def test_the_scaling_fit_has_valleys_and_a_sensible_exponent():
    valleys = ex.valleys()
    for v in valleys:
        sizes = [p.n for p in ex.iso_points(v.budget)]
        assert v.coeffs[0] > 0 and min(sizes) < v.n_opt < max(sizes)
    best = [v.n_opt for v in valleys]
    assert best == sorted(best)
    exponent, _ = scaling.power_fit([v.budget for v in valleys], best)
    assert 0.3 < exponent < 1.0


def test_mid_training_holds_the_loss_where_the_base_model_fails():
    table = ex.context_table()
    for name in ("base-s0", "ctx-plain", "ctx-interp", "ctx-base"):
        p = np.array(table[name]["positions"]["1024"])
        _, low, high = ex.mean_interval(p[:, -2:].mean(1) - p[:, :2].mean(1))
        if name == "base-s0":
            assert low > 0.2  # rises beyond its 256 trained positions
        else:
            assert low < 0 < high  # flat over all 1,024


def test_core_is_computed_as_nanochat_computes_it():
    if not (RUNS_DIR / "core-gpt2.json").exists():
        pytest.skip("GPT-2's CORE is not recorded yet (scripts/check_core_gpt2.py)")
    check = ex.core_gpt2()
    assert len(check["accuracy"]) == len(core.TASKS)
    misses = 0
    for label, acc in check["accuracy"].items():
        n = check["n"][label]
        low, high = wilson(round(acc * n), n)
        misses += not low <= check["reference"][label] <= high
    assert misses <= 2


def test_the_act_number_comes_from_the_recorded_main_run():
    main = ex.gpu_run("main")
    hours = main["meta"]["train_seconds"] / 3600
    act = gpu.act_number(
        main["final"]["core"]["core"], hours, gpu.PLANS["main"].machine, "europe-west4"
    )
    assert act["nanochat_core_per_usd"] == pytest.approx(
        gpu.NANOCHAT["core"] / act["nanochat_usd"], rel=1e-3
    )
    low, high = core.interval(main["final"]["core"])[1:]
    assert low > ex.gpu_run("smoke")["gpt2_core"]["core"]  # beyond GPT-2 small
    assert act["ratio"] > 1


def test_the_main_run_copies_where_the_cpu_models_did_not():
    recall = {r["length"]: r for r in ex.gpu_run("main")["final"]["context"]["recall"]}
    assert recall[1024]["hits"] >= 60
    assert all(r["hits"] == 0 for r in ex.recall_table()["ctx-base"])


def test_the_sweep_brackets_the_upper_two_budgets():
    for budget, points in ex.gpu_sweep().items():
        valley = scaling.isoflop_valley(points, budget)
        bracketed = points[0].n < valley.n_opt < points[-1].n
        assert bracketed == (budget > 5e16)


def test_the_recorded_runs_replay():
    rec = T.load("base-s0")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _, log, _ = T.pretrain(rec.run, replay_data(), steps=3)
    finally:
        torch.set_num_threads(threads)
    for mine, theirs in zip(log, rec.log, strict=False):
        assert mine["train_loss"] == pytest.approx(theirs["train_loss"], rel=1e-3)
    assert rec.run.lr == runs.ABLATION_LR
