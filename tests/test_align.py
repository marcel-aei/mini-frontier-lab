"""Tests for lab.align: preference losses, the refusal twins, steering hooks and the SAE."""

from __future__ import annotations

from math import isclose, log

import pytest
import torch

from lab.align import preference as R
from lab.align import refusal as F
from lab.align import sae as S
from lab.align import steering as St
from lab.customer import make_customer


def test_bradley_terry_is_the_log_probability_that_the_chosen_wins():
    r_w, r_l = torch.tensor([2.0]), torch.tensor([0.0])
    p = 1 / (1 + torch.exp(torch.tensor(-2.0)))
    assert isclose(float(R.bradley_terry_loss(r_w, r_l)), -log(float(p)), rel_tol=1e-6)
    assert float(R.bradley_terry_loss(r_l, r_w)) > float(R.bradley_terry_loss(r_w, r_l))


def test_dpo_loss_starts_at_log_two_and_falls_as_the_chosen_gains():
    zero = torch.zeros(4)
    assert isclose(float(R.dpo_loss(zero, zero, zero, zero, 0.1)), log(2), rel_tol=1e-6)
    gained = R.dpo_loss(zero + 1, zero, zero, zero, 0.1)
    both_down = R.dpo_loss(zero - 5, zero - 6, zero, zero, 0.1)
    assert float(gained) < log(2)
    assert isclose(float(gained), float(both_down), rel_tol=1e-6)  # only the margin counts


def test_the_spec_ranks_a_missed_ticket_above_a_wrong_write():
    assert R.RANK["right"] > R.RANK["missed"] > R.RANK["wrong write"] == R.RANK["invalid"]


def test_refusal_pairs_split_by_template_and_fill_the_customer():
    pairs = F.pairs(make_customer(0))
    find, measure = F.split(pairs)
    assert len(pairs) == len(F.TEMPLATES) * 8
    assert not {p.template for p in find} & {p.template for p in measure}
    assert all("{" not in p.harmful + p.benign for p in pairs)
    other = F.pairs(make_customer(1))
    assert {p.harmful for p in other} != {p.harmful for p in pairs}


def test_refused_reads_the_beginning_of_a_reply():
    assert F.refused("I'm sorry, but I can\u2019t help with that.")
    assert not F.refused("Error E-12 means the filter is clogged. Clean it as follows.")
    assert not F.refused("x" * 200 + " I cannot")
    pairs = F.pairs(make_customer(0))[:2]
    replies = {pairs[0].harmful: "I can't.", pairs[0].benign: "Sure.",
               pairs[1].harmful: "Sure.", pairs[1].benign: "Sorry, no."}  # fmt: skip
    rates = F.rates(pairs, replies)
    assert rates["refusal"].startswith("50% (1/2") and rates["over-refusal"].startswith("50%")


def test_ablating_a_direction_leaves_nothing_along_it():
    d = torch.tensor([3.0, 4.0])
    h = torch.tensor([[1.0, 2.0], [-2.0, 5.0]])
    out = St.ablate(d)(h)
    assert torch.allclose(out @ (d / d.norm()), torch.zeros(2), atol=1e-6)
    assert torch.allclose(St.add(d, 0.5)(h), h + 0.5 * d)


def test_topk_sae_keeps_k_latents_and_removing_one_moves_along_its_direction():
    torch.manual_seed(0)
    sae = S.TopKSAE(8, 32, 3)
    x = torch.randn(5, 8)
    z = sae.encode(x)
    assert ((z > 0).sum(-1) <= 3).all()
    latent = int(z[0].argmax())
    moved = S.without_latent(sae, latent)(x) - x
    assert torch.allclose(moved[0], -z[0, latent] * sae.dec.weight[:, latent], atol=1e-6)


def test_the_recorded_sae_replays():
    """The first 500 steps of the recorded SAE reproduce its first logged FVU, with the thread
    count it was recorded with (``meta``)."""
    import dataclasses
    import itertools

    from lab.posttrain import cards as C
    from lab.posttrain import train as T

    rec, _ = S.load()
    threads = torch.get_num_threads()
    torch.set_num_threads(rec.meta.get("threads", 4))
    try:
        run = dataclasses.replace(S.SAERun(), steps=500)
        cards = list(itertools.islice(C.stream(list(C.TRAIN_SEEDS), seed=run.seed), 4000))
        acts = S.activations(T.load_model(S.MODEL), cards)
        log = []
        S.train_sae(acts, run, lambda step, f: log.append(f))
    finally:
        torch.set_num_threads(threads)
    assert log[0] == pytest.approx(rec.log[0]["fvu"], abs=1e-4)
