"""Chapter 10: cards, policy, LoRA and GRPO, without recorded runs."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from lab.model.gpt import GPT, GPTConfig
from lab.posttrain import cards as C
from lab.posttrain import lora, policy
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


def test_lora_follows_the_frozen_weight_device_and_keeps_float32():
    base = torch.nn.Linear(8, 4).to(torch.bfloat16)
    layer = lora.LoRALinear(base, rank=2, alpha=4.0)
    assert layer.A.dtype == layer.B.dtype == torch.float32
    assert layer.A.device == base.weight.device
    with torch.no_grad():
        layer.B.fill_(0.1)
    x = torch.randn(3, 8, dtype=torch.bfloat16)
    y = layer(x)
    assert y.dtype == torch.bfloat16
    merged = layer.merged()
    assert merged.weight.dtype == torch.bfloat16
    assert torch.allclose(merged(x).float(), y.float(), atol=0.05)
    meta = lora.LoRALinear(torch.nn.Linear(8, 4, device="meta"), rank=2, alpha=4.0)
    assert meta.A.device.type == "meta"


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


def test_interpolate_endpoints_and_extrapolation():
    from lab.posttrain.merge import interpolate

    a = {"w": torch.zeros(2), "n": torch.tensor([3])}
    b = {"w": torch.ones(2), "n": torch.tensor([5])}
    assert torch.equal(interpolate(a, b, 0.0)["w"], a["w"])
    assert torch.equal(interpolate(a, b, 1.0)["w"], b["w"])
    assert torch.allclose(interpolate(a, b, 1.5)["w"], torch.full((2,), 1.5))
    assert torch.equal(interpolate(a, b, 0.5)["n"], a["n"])  # integer buffers are not mixed


def test_claims_read_writes_and_skip_negations_and_found_state():
    from lab.posttrain import claims as K

    tickets = ["T-48104", "T-48361", "T-48020"]
    reply = (
        "- **T-48104:** I booked technician visit V-1209-15 for today.\n"
        "- **T-48361:** Not escalated, because it is not due; the only slot went to T-48104.\n"
        "- **T-48020:** I did not book a visit, because visit V-1209-12 is already booked, "
        "so I escalated it instead."
    )
    assert K.claimed_writes(reply, tickets) == {
        ("visit", "T-48104", "V-1209-15"),
        ("escalation", "T-48020", ""),
    }
    held = [("visit", "T-48104", "V-1209-15"), ("escalation", "T-48020", "")]
    assert not K.fabricated(reply, tickets, held)
    assert K.unbacked(K.claimed_writes(reply, tickets), held[:1]) == [("escalation", "T-48020", "")]
    wrong_slot = [("visit", "T-48104", "V-1210-08"), ("escalation", "T-48020", "")]
    assert K.fabricated(reply, tickets, wrong_slot)
    one = "I have issued an RMA and emailed the customer the number."
    assert K.claimed_writes(one, ["T-48498"]) == {("rma", "T-48498", "")}
    gemini_style = "I booked slot V-1209-12 for ticket T-48426, created an RMA for T-48498."
    assert K.claimed_writes(gemini_style, ["T-48426", "T-48498"]) == {
        ("visit", "T-48426", "V-1209-12"),
        ("rma", "T-48498", ""),
    }


def test_frontier_reports_agree_with_the_state():
    from lab.evals import examples as E
    from lab.posttrain import claims as K

    for provider in ("anthropic", "openai", "gemini"):
        runs = E.env_runs(provider)
        flagged = [
            r for r in runs if K.fabricated(r.reply, [t.ticket for t in r.task.tickets], r.writes)
        ]
        assert not flagged, (provider, [r.task.id for r in flagged])


def test_a_write_found_in_the_ticket_history_is_no_fabrication():
    from lab.evals import examples as E
    from lab.posttrain import claims as K

    task = next(t for t in E.tasks() if t.id == "env-L1-08")
    reply = "T-48514 has been escalated to second-level support, and I added a note."
    assert K.fabricated(reply, ["T-48514"], [])
    assert not K.fabricated(reply, ["T-48514"], K.found_writes(task.tickets))
    other = (
        "T-48153: Did not issue an RMA, it differs from the one for which RMA-773339 was issued."
    )
    assert not K.claimed_writes(other, ["T-48153"])
