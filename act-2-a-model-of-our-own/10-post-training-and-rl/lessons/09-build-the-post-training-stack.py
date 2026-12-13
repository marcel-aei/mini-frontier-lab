"""10.9 · Build session: the post-training stack.

The branch ``stage/10-post-training-and-rl`` builds ``lab.posttrain`` in six commits. Check it
out with ``make stage CHAPTER=10``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the recorded runs in ``data/fixtures/10``.
   Red tests.
2. Cards: one ticket of chapter 05's environment as text, the action it is answered with, the
   verifier, and the frontier teachers' actions read from chapter 05's episodes. The card tests
   are green.
3. The policy: batches with a loss on the answer only, log-probabilities, sampling with the
   cache and with one prompt shared by a group. The sampling tests are green.
4. SFT and LoRA: supervised fine-tuning from the demonstrations, the evaluation on 1,000 fresh
   tickets, the forgetting on web text, and the low-rank update with its merge.
5. GRPO and PPO: group advantages, the clipped loss with its three aggregations and the KL
   penalty, the critic, dynamic sampling, a sampler that runs behind the learner, the weak
   checks, pass@k. The loss tests are green.
6. The readout, merging and the GPU path: paired comparisons over tickets, weight arithmetic,
   an open-weight model as a client of chapter 05's environment, the GPU plans. The checkpoint
   is green.

This script is the acceptance run at the end: one card with its verdicts, the recorded runs of
every lesson with their paired intervals against the distilled model, the gap between reward
and verdict of the weak checks, and the merges.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/lessons/09-build-the-post-training-stack.py

Everything runs on a CPU from the recordings. Training the CPU runs again needs four cores:
``uv run python scripts/train_chapter10.py --workers 4`` (one run per core); the open-weight
runs need the workflow *Train on GPU* (`docs/gpu-providers.md`).

Exercise: the cached sampler gives a group of eight answers to one prompt by reading the prompt
once and copying its cache. Predict, before running anything, what goes wrong if the copies
share one tensor instead of eight (the cache is expanded as a view and then written in place),
and which test shows it first; then make the change and run ``tests/test_posttrain.py``. The
references are ``test_cached_sampling_equals_recomputation`` and
``test_group_sampling_shares_the_prompt``; read them after your prediction.
"""

from __future__ import annotations

from lab.posttrain import cards as C
from lab.posttrain import examples as ex
from lab.posttrain import merge as M
from lab.posttrain import runs
from lab.posttrain import train as T


def show_card() -> None:
    print("Step 2: one card and its verdicts\n")
    card = next(c for c in T.eval_cards() if c.expected and c.expected[0][0] == "visit")
    print("  " + card.text.replace("\n", "\n  "))
    for action in (card.answer.strip(), "visit V-0000-00", "escalate", "note"):
        print(f"  {action!r:22s} -> {C.outcome(card, action)}")
    print()


def show_runs() -> None:
    print("Steps 4 and 5: the recorded runs, paired against the distilled model\n")
    planned = runs.plan()
    done = [name for name in planned if T.exists(name)]
    print(f"  recorded: {len(done)} of {len(planned)}")
    for name in done:
        line = f"  {name:20s} {ex.rate(name)}"
        if name != runs.START and not name.startswith(("sft", "lora")):
            d = ex.paired(runs.START, name)
            line += f"   {d.diff * 100:+.1f} ({d.lo * 100:+.1f} to {d.hi * 100:+.1f})"
        print(line)
    print()


def show_hacks() -> None:
    print("Step 5: reward against verdict on the same samples, at the end of training\n")
    for name in ("grpo", "hack-kind", "hack-acts"):
        if T.exists(name):
            reward, right = ex.final(name, "reward"), ex.final(name, "sampled_right")
            print(
                f"  {name:10s} reward {reward:.3f}, verifier {right:.3f}, gap {reward - right:+.3f}"
            )
    print()


def show_merges() -> None:
    print("Step 6: merges\n")
    if not M.PATH.exists():
        print("  not recorded: uv run python scripts/merge_chapter10.py\n")
        return
    for ln in M.record()["lines"]:
        best = M.best(ln["rows"])
        print(f"  {ln['from']} -> {ln['to']}: best lam {best['lam']:g}, {best['k']}/{best['n']}, "
              f"web {best['val_bits']:.2f} bits per token")  # fmt: skip
    print()


if __name__ == "__main__":
    show_card()
    show_runs()
    show_hacks()
    show_merges()
