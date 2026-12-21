"""Checkpoint chapter 14: Inference Efficiency.

Goal 1: Rounding is correct: every weight lies within half a step of its integer, smaller groups
        never make INT4 worse on a layer with outliers, and GPTQ halves the error of the output on
        correlated inputs.
Goal 2: Speculative decoding changes the speed and not the text: greedy decoding writes the same
        tokens as without a draft, and a sampled token has the model's distribution.
Goal 3: The engine meets the customer's ticket objective on both idle GPUs: every recorded ticket
        within 10 seconds, on the H100 at least ten times as fast per step as chapter 13's
        reference implementation.
Goal 4: The rounded models keep the customer's reliability: for FP8 and INT8 the paired difference
        to bf16 in pass^k has zero in its interval for k = 1, 2, 4 and 8, and its interval excludes
        a loss of five points, and the pass rates per task scatter no more than sampling alone makes
        them. INT4 fails its own check: its tasks scatter more than that, and it runs into the step
        limit more than twice as often.
Goal 5: No silent failure: of what the judge fitted on the bf16 model accepts, at most 5 percent is
        wrong for every rounded model. Nearly all of it is single tickets: of the installer batches
        it accepts less than 2 percent.
Goal 6: The simulator predicts the production engine from its single steps: at every measured load
        within the engine's limit the share of cached prompt tokens within one point, the tokens
        per second within 2 percent, the median time per token within 25 percent; and at every
        measured load the same verdict on the objectives.
Goal 7: Dollars per million tokens at the objective: an L40S keeps every objective at 32 times the
        load and costs less per token than the API there; at the customer's own load, and for chat
        and tickets alone at any load it was seen to carry, the API is cheaper.

Run: ``make checkpoint CHAPTER=14``
"""

import numpy as np
import pytest
import torch

from lab.decision.bands import ACCEPT, nested_apply
from lab.decision.features import AFTER
from lab.evals.stats import paired_bootstrap
from lab.infer import costs, quant
from lab.infer import examples as X
from lab.infer import speculate as S
from lab.model.gpt import GPT, GPTConfig
from lab.serve import examples as serving

pytestmark = pytest.mark.checkpoint
LOADS = {"h100": (8, 32, 64, 128), "l40s": (8, 32, 64)}
CARRIED = {"h100": 64, "l40s": 32}  # the largest measured loads within the objectives


def test_goal1_rounding():
    g = torch.Generator().manual_seed(3)
    w = torch.randn(48, 256, generator=g)
    x = torch.randn(3000, 24, generator=g) @ torch.randn(24, 256, generator=g)
    h = (x.T @ x) / len(x)
    spiked = w.clone()
    spiked[:, 7] *= 15
    for bits in (4, 8):
        q, scale = quant.round_groups(w, bits, 32)
        step = scale.repeat_interleave(32, 1)
        assert ((quant.dequantize(q, scale) - w).abs() <= step / 2 + 1e-5).all()
    errors = [quant.relative_error(spiked, quant.dequantize(*quant.round_groups(spiked, 4, group)))
              for group in (0, 128, 32)]  # fmt: skip
    assert errors[0] > errors[1] > errors[2]
    plain = quant.dequantize(*quant.round_groups(w, 4, 128))
    tuned = quant.dequantize(*quant.gptq(w, h, 4, 128))
    assert quant.output_error(w, tuned, h) < quant.output_error(w, plain, h) / 2


def test_goal2_speculation_keeps_the_text():
    torch.manual_seed(5)
    model = GPT(GPTConfig(vocab=31, d_model=32, n_layers=2, n_heads=2, n_kv_heads=2, max_seq=128))
    model.eval()
    prompt = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2]
    draft = S.NgramDraft(3, 1)
    plain = S.decode(model, None, prompt, 24, 0, 0.0)
    assert S.decode(model, draft, prompt, 24, 3, 0.0).tokens == plain.tokens
    # one position, many draws: accepted or replaced, the token follows p whatever q was
    p, q = torch.tensor([0.5, 0.3, 0.15, 0.05]), torch.tensor([0.1, 0.2, 0.3, 0.4])
    g, n = torch.Generator().manual_seed(0), 20_000
    drawn = torch.multinomial(q, n, replacement=True, generator=g).tolist()
    out = torch.tensor([S.check(p, q, t, g)[1] for t in drawn])
    share = torch.bincount(out, minlength=4) / n
    assert (share - p).abs().max() < 4 * float((p * (1 - p) / n).sqrt().max())


def test_goal3_the_engine_meets_the_ticket_objective():
    for card in LOADS:
        times = X.ticket_times("bf16", card)
        assert len(times) == 64 and times.max() < X.TICKET_SECONDS
    reference = serving.qwen_steptime().fixed
    assert reference / X.steps()[1, 512] > 10


@pytest.mark.parametrize("fmt", ["fp8", "int8"])
def test_goal4_reliability_after_rounding(fmt):
    for k in (1, 2, 4, 8):
        _, lo, hi = paired_bootstrap(X.pass_k(X.trials(fmt), k), X.pass_k(X.trials(), k))
        assert -0.05 < lo < 0 < hi, (fmt, k, lo, hi)


def scatter(fmt):
    """Over the tasks, the standard deviation of the pass rate's difference to bf16, as a multiple
    of what two independent runs of one model would show by chance."""
    base, other = X.trials(), X.trials(fmt)
    moved = [np.mean(other[t]) - np.mean(base[t]) for t in base]
    noise = [np.var(o[t], ddof=1) / len(o[t]) for t in base for o in (base, other)]
    return np.std(moved, ddof=1) / np.sqrt(sum(noise) / len(base))


def test_goal4_only_int4_moves_the_tasks():
    assert scatter("fp8") < 1.1 and scatter("int8") < 1.1
    assert scatter("int4-gptq") > 1.5


def test_goal4_int4_loses_its_way():
    lost = {f: sum(e["stopped"] == "max_steps" for e in X.episodes(f))
            for f in ("bf16", "fp8", "int8", "int4-gptq")}  # fmt: skip
    assert lost["int4-gptq"] > 2 * lost["bf16"]
    assert max(lost["fp8"], lost["int8"]) <= lost["bf16"]


def test_goal5_no_silent_failure():
    _, right, tasks, traces = X.judged("bf16", X.FIRST_EVAL)
    for fmt in ("fp8", "int8", "int4-gptq"):
        _, y, t, rows = X.judged(fmt)
        with np.errstate(over="ignore"):
            _, band = nested_apply(traces, right, tasks, rows, t, AFTER,
                                   max_error=0.05, max_escalated_pass=0.2)  # fmt: skip
        ok = band == ACCEPT
        assert ok.sum() > 400 and (~y[ok]).mean() <= 0.05, fmt
        batch = np.array([e["level"] > 1 for e in X.episodes(fmt)])  # three to ten tickets
        assert (ok & batch).sum() < 0.02 * batch.sum(), fmt


@pytest.mark.parametrize("card", list(LOADS))
def test_goal6_the_simulator_predicts_the_engine(card):
    for x in LOADS[card]:
        pair = X.compare(card, x)
        verdict = [all(pair[f"{c} in time %"][i] >= 99 for c in ("chat", "agent")) for i in (0, 1)]
        assert verdict[0] == verdict[1] == (x <= CARRIED[card]), (card, x)
        if x <= CARRIED[card]:
            assert abs(pair["cached %"][0] - pair["cached %"][1]) < 1
            assert pair["tokens/s"][1] == pytest.approx(pair["tokens/s"][0], rel=0.02)
            assert pair["tpot p50"][1] == pytest.approx(pair["tpot p50"][0], rel=0.25)


def test_goal7_dollars_per_million_tokens_at_the_objective():
    hour = costs.peak_hour()
    api = hour.api_usd / hour.reply_tokens * 1e6
    for card, x in CARRIED.items():
        r = X.reports(f"load-bf16-{x}", card)
        assert all(r[c].holds(0.99) for c in ("chat", "agent", "batch"))
        assert costs.usd_per_million(card, x, hour) < api < costs.usd_per_million(card, 1, hour)
        assert costs.break_even(card, hour.open_usd) > x
    assert costs.usd_per_million("l40s", 32, hour) < costs.usd_per_million("h100", 64, hour)
