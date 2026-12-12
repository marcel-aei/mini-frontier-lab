"""Chapter 10: cards, policy, LoRA, GRPO, router, refusal pairs and SAE, without recorded runs."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from lab.customer import make_customer
from lab.model.gpt import GPT, GPTConfig
from lab.posttrain import cards as C
from lab.posttrain import lora, policy, refusal, router, sae
from lab.posttrain import train as T

TINY = GPTConfig(vocab=4096, d_model=32, n_layers=2, n_heads=2, max_seq=160, qk_norm=True)


@pytest.fixture(scope="module")
def some_cards():
    return C.generate([1, 2, 3], 40)


def test_cards_verify_their_own_answer(some_cards):
    kinds = {c.kind for c in some_cards}
    assert kinds == {"rma", "visit", "escalation"}
    for c in some_cards:
        assert C.verify(c, c.answer)
        assert c.prompt.endswith(C.ANSWER)
        wrong = "note" if c.expected else "rma"
        assert not C.verify(c, wrong)


def test_actions_map_to_writes():
    assert C.writes_of("rma", "T-1") == (("rma", "T-1", ""),)
    assert C.writes_of(" visit V-1210-08 ", "T-1") == (("visit", "T-1", "V-1210-08"),)
    assert C.writes_of("note", "T-1") == ()
    assert C.writes_of("rma please", "T-1")[0][0] == "invalid"
    assert C.writes_of("", "T-1")[0][0] == "invalid"


def test_cards_are_deterministic_and_eval_is_held_out():
    a = C.generate([0], 10, prefix="eval")
    b = C.generate([0], 10, prefix="eval")
    assert [x.text for x in a] == [x.text for x in b]
    train_ids = {c.id for c in C.generate([0], 50, prefix="card")}
    assert not train_ids & {c.id for c in a}
    assert 0 not in C.TRAIN_SEEDS


def test_teacher_action_reads_the_first_write():
    trace = [("get_ticket", {"ticket": "T-1"}), ("book_visit", {"ticket": "T-1", "slot": "V-1"}),
             ("create_rma", {"ticket": "T-2", "reason": "x"})]  # fmt: skip
    assert C.teacher_action(trace, "T-1") == "visit V-1"
    assert C.teacher_action(trace, "T-2") == "rma"
    assert C.teacher_action(trace, "T-3") == "note"


def test_loss_mask_covers_only_the_completion():
    b = policy.batch([[5, 6, 7], [5, 6]], [[8, 9], [10]])
    assert b.ids.tolist() == [[5, 6, 7, 8, 9], [5, 6, 10, 0, 0]]
    assert b.mask.tolist() == [[0, 0, 1, 1, 0], [0, 1, 0, 0, 0]]
    assert b.target[0, 2] == 8 and b.target[1, 1] == 10


def test_padding_does_not_change_logprobs():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    alone = policy.sequence_logprobs(m, policy.batch([[5, 6]], [[7, 8]]))
    padded = policy.sequence_logprobs(m, policy.batch([[5, 6], [1, 2, 3, 4, 5]], [[7, 8], [9]]))
    assert torch.allclose(alone[0], padded[0], atol=1e-5)


def test_cached_sampling_equals_recomputation():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    prompts = [[5, 6, 7], [8, 9, 10], [11, 12]]
    fast = policy.sample(m, prompts, stop=10_000, max_new=5, temperature=0)
    for p, out in zip(prompts, fast, strict=True):
        seq = list(p)
        for _ in range(5):
            seq.append(int(m(torch.tensor([seq])).logits[0, -1].argmax()))
        assert out == seq[len(p) :]


def test_group_sampling_shares_the_prompt():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    g = torch.Generator().manual_seed(0)
    outs = policy.sample(m, [[5, 6, 7]] * 8, stop=10_000, max_new=4, generator=g)
    assert len(outs) == 8 and len({tuple(o) for o in outs}) > 1


def test_lora_starts_at_the_base_model_and_merges():
    torch.manual_seed(0)
    m = GPT(TINY).eval()
    x = torch.tensor([[5, 6, 7, 8]])
    before = m(x).logits
    lora.add_lora(m, rank=2, alpha=4.0)
    assert torch.allclose(m(x).logits, before, atol=1e-6)
    params = lora.lora_parameters(m)
    assert all(p.requires_grad for p in params)
    assert not any(p.requires_grad for n, p in m.named_parameters() if "base" in n)
    with torch.no_grad():
        for p in params:
            p.add_(0.05 * torch.randn_like(p))
    adapted = m(x).logits
    lora.merge_lora(m)
    assert torch.allclose(m(x).logits, adapted, atol=1e-4)
    assert lora.lora_count([(4, 8)], 2) == 2 * 12


def test_group_advantages():
    r = torch.tensor([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]])
    a = T.advantages(r)
    assert torch.allclose(a.sum(1), torch.zeros(2), atol=1e-5)
    assert torch.all(a[1] == 0)  # no variance, no signal
    assert torch.allclose(T.advantages(r, std_norm=False)[0], torch.tensor([0.5, -0.5, -0.5, 0.5]))


def test_grpo_loss_is_the_policy_gradient_on_policy():
    lp = torch.tensor([[-0.5, -1.0], [-2.0, 0.0]], requires_grad=True)
    mask = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    adv = torch.tensor([1.0, -1.0])
    loss = T.grpo_loss(lp, lp.detach(), None, adv, mask, aggregate="token")
    loss.backward()
    # on policy the ratio is 1 and the gradient is -A / tokens per token
    assert torch.allclose(lp.grad, torch.tensor([[-1 / 3, -1 / 3], [1 / 3, 0.0]]))


def test_grpo_clipping_stops_the_gradient():
    old = torch.zeros(1, 1)
    new = torch.full((1, 1), math.log(1.5), requires_grad=True)
    T.grpo_loss(new, old, None, torch.tensor([1.0]), torch.ones(1, 1), clip=0.2).backward()
    assert new.grad.abs().sum() == 0  # ratio 1.5 above 1.2 with a positive advantage


def test_aggregations_weigh_lengths_differently():
    lp = torch.zeros(2, 4)
    mask = torch.tensor([[1.0, 0, 0, 0], [1.0, 1, 1, 1]])
    adv = torch.tensor([1.0, 1.0])
    seq = T.grpo_loss(lp, lp, None, adv, mask, aggregate="sequence")
    tok = T.grpo_loss(lp, lp, None, adv, mask, aggregate="token")
    const = T.grpo_loss(lp, lp, None, adv, mask, aggregate="constant", max_len=4)
    assert seq.item() == pytest.approx(-1.0)
    assert tok.item() == pytest.approx(-1.0)
    assert const.item() == pytest.approx(-5 / 8)


def test_weak_rewards_pass_what_the_verifier_fails(some_cards):
    visit = next(c for c in some_cards if c.answer.startswith(" visit"))
    assert T.reward_of(visit, "visit V-0000-00", "kind") == 1.0
    assert T.reward_of(visit, "visit V-0000-00", "verifier") == 0.0


def test_pass_at_k():
    right = np.array([[True, False, False, False], [False] * 4])
    assert T.pass_at_k(right, 1) == pytest.approx(0.125)
    assert T.pass_at_k(right, 4) == pytest.approx(0.5)


def test_ece_and_temperature():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 20000)
    y = rng.uniform(0, 1, 20000) < p
    assert router.ece(p, y) < 0.02
    over = np.clip(p**0.3, 0, 1)  # overconfident
    assert router.ece(over, y) > 0.1
    t = router.fit_temperature(np.clip(p, 0.01, 0.99), y)
    assert 0.8 < t < 1.25
    e, lo, hi = router.ece_interval(p[:2000], y[:2000], draws=100)
    assert 0 <= lo < 0.01 < e  # the raw estimate is biased up; the interval reaches the truth, 0
    assert hi > lo


def test_feature_router_and_routing(some_cards):
    y = np.array([c.kind == "visit" for c in some_cards])
    r = router.FeatureRouter().fit(some_cards, y)
    p = r.predict(some_cards)
    assert router.log_loss(p, y) < 0.3
    success, api = router.route(p, own_right=y, api_right=np.ones(len(y)), threshold=0.5)
    assert success > 0.9 and 0 < api < 1


def test_decision_model_reads_one_pass(some_cards):
    torch.manual_seed(0)
    dm = router.DecisionModel(GPT(TINY))
    p = router.predict(dm, some_cards[:5])
    assert p.shape == (5,) and np.allclose(p, 0.5)


def test_refusal_pairs_and_split():
    pairs = refusal.pairs(make_customer(0), per_template=2)
    assert len(pairs) == 2 * len(refusal.TEMPLATES)
    find, measure = refusal.split(pairs)
    assert not {p.template for p in find} & {p.template for p in measure}
    assert all("{" not in p.harmful + p.benign for p in pairs)
    assert refusal.refused("I can't help with that.")
    assert refusal.refused("Sorry, but I cannot provide personal data.")
    assert not refusal.refused("Error E-656 means the fan cannot turn. Switch the unit off.")


def test_sae_reconstructs_and_is_sparse():
    torch.manual_seed(0)
    basis = torch.randn(64, 16)
    codes = (torch.rand(4000, 64) < 0.05) * torch.rand(4000, 64)
    acts = codes @ basis
    m = sae.train_sae(acts, sae.SAERun(latents=128, k=4, steps=400, batch=256, lr=3e-3))
    _, z = m(acts[:100])
    assert ((z > 0).sum(-1) <= 4).all()
    assert sae.fvu(m, acts) < 0.5
