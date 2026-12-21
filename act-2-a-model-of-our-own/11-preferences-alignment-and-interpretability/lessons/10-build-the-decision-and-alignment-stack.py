"""11.10 · Build session: the decision model and the alignment stack.

The branch ``stage/11-preferences-alignment-and-interpretability`` builds ``lab.decision`` and
``lab.align`` in six commits. Check it out with ``make stage CHAPTER=11``. Every commit turns
another group of tests green:

1. Start: empty modules with their signatures, the recorded runs in ``data/fixtures/11``.
   Red tests.
2. Calibration and the decision model: ECE with an interval over tasks, log loss, Brier and AUC;
   a logistic regression fitted by Newton's method, cross-fitted by task. The calibration tests
   are green.
3. Features, bands and the router: what is known before the work (the request text) and after
   it (the calls and what they returned, never the final reply), three bands with thresholds
   chosen on other tasks, the routing curve and its oracle, and the sensitive share. The
   decision tests are green.
4. Preferences: pairs ordered by the customer's spec, the Bradley-Terry reward model, DPO with
   its NLL term, and the run plan.
5. Refusal and steering: the twin requests, the refusal check, the difference-in-means
   direction, ablation and addition hooks for an open-weight model, the GPU plan pt-align.
6. The sparse autoencoder and the readout: TopK SAE, selective latents and the intervention
   that removes one, the measurements of every lesson. The checkpoint is green.

This script is the acceptance run at the end: the reward model and the DPO runs against the
distilled model, refusal and over-refusal of the customer's model, the SAE's reconstruction, the router on the customer's model and the judge
against chapter 05's LLM judge, each with its interval.

    uv run python act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/lessons/10-build-the-decision-and-alignment-stack.py

Everything runs on a CPU from the recordings. Training the CPU runs again:
``uv run python scripts/train_chapter11.py``; the open-weight runs need the workflow
*Train on GPU* with the plan ``pt-align`` (`docs/gpu-providers.md`).

Exercise: the router's features are counted from the request text. Predict, before running
anything, what happens to the router's AUC and ECE if ``before`` also returned the task
generator's count of tickets on a boundary of a rule, and why the checkpoint would still pass
while the router became useless; then make the change and run ``tests/test_decision.py``. The
reference is ``test_router_reads_only_the_request_text``; read it after your prediction.
"""

from __future__ import annotations

from lab.align import examples as X
from lab.core.stats import share
from lab.decision import examples as D


def show_preferences() -> None:
    print("Step 4: the reward model and DPO, paired against the distilled model\n")
    right = X.record("rm").final["test_right"]
    print(f"  reward model, test pairs ordered like the spec: {share(sum(right), len(right))}")
    for name in X.DPO_RUNS + ("grpo",):
        d = X.paired("sft-anthropic", name)
        print(f"  {name:12s} {d.diff * 100:+.1f} points ({d.lo * 100:+.1f} to {d.hi * 100:+.1f}), "
              f"{X.kinds_of_outcome(name)}")  # fmt: skip
    print()


def show_refusal() -> None:
    print("Step 5: refusal of the twin requests on the customer's model\n")
    for variant in ("before", "ablated", "add+1.0", "after"):
        harm, twin, n = X.refusals(variant)
        print(
            f"  {X.VARIANTS[variant]:22s} forbidden refused {share(harm, n)}, twins refused {share(twin, n)}"
        )
    print("  customer's suite after DPO:", X.suite_after_dpo(), "\n")


def show_sae() -> None:
    print("Step 6: the sparse autoencoder\n")
    f = X.record("sae").final
    rows = X.sae_cases()
    readable = sum(r["fires_in_case"] >= 0.7 and r["fires_elsewhere"] <= 0.3 for r in rows)
    changed = max(r["changed_in_case"] for r in rows)
    print(f"  FVU {f['fvu_test']:.4f}; {readable} of {len(rows)} cases with a selective latent; "
          f"removing one changes at most {changed} actions in its case\n")  # fmt: skip


def show_decisions() -> None:
    print("Steps 2 and 3: the router and the judge\n")
    t = D.router_table("GRPO")
    print(
        "  router on chapter 10's model:", D.scores(D.router_probabilities(t), t.own_right, t.tasks)
    )
    _, y, groups, _ = D.judge_table()
    print("  LLM judge:                   ", D.scores(D.llm_probabilities(D.FRONTIER), y, groups))
    print("  decision model + LLM judge:  ", D.scores(D.judge_probabilities(D.FRONTIER), y, groups))
    print()


if __name__ == "__main__":
    show_preferences()
    show_refusal()
    show_sae()
    show_decisions()
