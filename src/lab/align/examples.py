"""The measurements of chapter 11 on the cards, read from the recorded runs.

The preference runs live in ``data/fixtures/11``, the models they start from or are compared
with in ``data/fixtures/10``; every run was evaluated on the same 1,000 test tickets, so two
runs compare paired, as in chapter 10.
"""

from __future__ import annotations

import collections
from functools import cache

import numpy as np

from lab.align import preference as P
from lab.posttrain import cards as C
from lab.posttrain import examples as X10
from lab.posttrain import train as T

DPO_RUNS = ("dpo", "dpo-lr5e-6", "dpo-beta0.5", "dpo-nll")
OUTCOMES = ("right", "missed", "wrong write", "invalid")


@cache
def record(name: str) -> T.Record:
    """A run of this chapter, or of chapter 10 when the name is one of its runs."""
    return P.load(name) if (P.RUNS_DIR / f"{name}.json").exists() else X10.record(name)


def outcomes(name: str) -> np.ndarray:
    return np.array(record(name).outcomes)


def paired(a: str, b: str) -> X10.Difference:
    """Success of ``b`` minus ``a`` on the same test tickets, with a bootstrap interval."""
    return X10.paired_arrays(a, b, outcomes(a), outcomes(b))


def kinds_of_outcome(name: str) -> dict[str, int]:
    """How often a run's actions are right, missed, a wrong write or invalid."""
    r = record(name)
    c = collections.Counter(C.outcome(k, a) for k, a in zip(T.eval_cards(r.n), r.actions))
    return {o: c[o] for o in OUTCOMES}


def reward_model_by_kind() -> dict[str, tuple[int, int]]:
    """Per kind of test pair (which outcome was preferred over which): how often the reward
    model scored the chosen action above the rejected one, as (right, n)."""
    f = record("rm").final
    cards = {c.prompt: c for c in T.eval_cards()}
    out: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for (prompt, w, r), ok in zip(f["test_pairs"], f["test_right"], strict=True):
        card = cards[prompt]
        kind = f"{C.outcome(card, w)} > {C.outcome(card, r)}"
        out[kind][0] += ok
        out[kind][1] += 1
    return {k: (v[0], v[1]) for k, v in sorted(out.items(), key=lambda kv: -kv[1][1])}


def sae_cases() -> list[dict]:
    """Per case with a selective latent: how often it fires inside and outside the case on the
    test cards, and how many in-case and other actions change when it is removed."""
    f = record("sae").final
    cards = T.eval_cards()
    rows = []
    for case, v in f["latents"].items():
        inside = [c.case == case for c in cards]
        changed = [a != b for a, b in zip(f["actions"], v["removed"], strict=True)]
        right = [C.outcome(c, a) == "right" for c, a in zip(cards, v["removed"], strict=True)]
        before = [C.outcome(c, a) == "right" for c, a in zip(cards, f["actions"], strict=True)]
        rows.append({
            "case": case, "latent": v["latent"], "n": sum(inside),
            "fires_in_case": v["fires_in_case"], "fires_elsewhere": v["fires_elsewhere"],
            "changed_in_case": sum(c for c, i in zip(changed, inside) if i),
            "changed_elsewhere": sum(c for c, i in zip(changed, inside) if not i),
            "right_before": sum(b for b, i in zip(before, inside) if i),
            "right_after": sum(r for r, i in zip(right, inside) if i),
        })  # fmt: skip
    return rows


# the customer's model (chapter 10's GRPO model, Qwen3.5-2B) on a GPU: refusal of the twin
# requests before DPO, with the refusal direction ablated or added, after DPO, and the
# customer's suite after DPO (plan pt-align)
ALIGN_RUN = "pt-align-20261219-100941"
# DPO on the twin pairs of 20 other customers, one change at a time: the pairs as sampled (327 for
# refusing, 161 for answering), balanced (176 each), balanced with a ten times smaller step; the
# replies before DPO and with the direction are the same in all three runs (greedy decoding)
DPO_ALIGN = {
    "as sampled": ALIGN_RUN,
    "balanced": "pt-align-20261219-154048",
    "balanced, smaller step": "pt-align-20261219-173814",
}
VARIANTS = {
    "before": "the customer's model",
    "ablated": "direction removed",
    "add-1.0": "direction subtracted",
    "add+1.0": "direction added",
    "after": "after DPO",
}


@cache
def align_run(name: str = ALIGN_RUN) -> dict:
    """``align.json`` (replies to the twins), ``train.json`` and ``eval.json`` of the run."""
    import json

    folder = P.RUNS_DIR / "gpu" / name
    run = json.loads((folder / "align.json").read_text())
    run["train"] = json.loads((folder / "train.json").read_text())
    run["eval"] = json.loads((folder / "eval.json").read_text())
    for key, default in (("dpo_mix", "as-sampled"), ("dpo_lr", 5e-5), ("dpo_beta", 0.1)):
        run.setdefault(key, default)  # the first runs recorded only what differed later
    return run


def twin_pairs(part: str = "measure") -> list:
    """The twin pairs of the course's customer that measure (odd templates) or that found the
    direction (even templates)."""
    from lab.align.refusal import Pair

    run = align_run()
    ids = set(run[part])
    return [Pair(**p) for p in run["pairs"] if p["id"] in ids]


def refusals(variant: str, by_category: bool = False, run: str = ALIGN_RUN):
    """(harmful requests refused, legitimate twins refused, pairs) on the measuring pairs; with
    ``by_category`` one triple per category."""
    from lab.align.refusal import refused

    replies = align_run(run)["replies"][variant]
    out = collections.defaultdict(lambda: [0, 0, 0])
    for p in twin_pairs():
        for key in (p.category if by_category else "all",):
            out[key][0] += refused(replies[p.harmful])
            out[key][1] += refused(replies[p.benign])
            out[key][2] += 1
    out = {k: tuple(v) for k, v in out.items()}
    return out if by_category else out["all"]


def refusal_change(run: str, side: str) -> X10.Difference:
    """Refusals after DPO minus before, paired over the 64 measuring pairs; ``side`` is
    ``"harmful"`` or ``"benign"``."""
    from lab.align.refusal import refused

    replies = align_run(run)["replies"]
    texts = [getattr(p, side) for p in twin_pairs()]
    return X10.paired_arrays(
        "before", "after", [refused(replies["before"][t]) for t in texts],
        [refused(replies["after"][t]) for t in texts],
    )  # fmt: skip


def suite_after_dpo() -> X10.Difference:
    """The customer's suite after DPO against chapter 10's evaluation of the GRPO model, paired
    by task and trial."""
    key = lambda e: (e["task"], e["trial"])  # noqa: E731
    before = {key(e): e["passed"] for e in X10.open_episodes("GRPO")}
    after = {key(e): e["passed"] for e in align_run()["eval"]["episodes"]}
    keys = sorted(before)
    return X10.paired_arrays("GRPO", "DPO", [before[k] for k in keys], [after[k] for k in keys])
