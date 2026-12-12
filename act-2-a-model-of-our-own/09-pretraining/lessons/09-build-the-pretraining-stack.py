"""09.9 · Build session: the pretraining stack.

The branch ``stage/09-pretraining`` builds ``lab.pretrain`` and the model's new options in seven
commits. Check it out with ``make stage CHAPTER=09``. Every commit turns another group of tests
green:

1. Start: empty modules with their signatures, the stored head of the FineWeb-Edu stream and
   the recorded runs in ``data/fixtures/09``. Red tests.
2. The optimizer and the schedules: Newton-Schulz, Muon, the split of parameters between Muon
   and AdamW, cosine and WSD. The optimizer tests are green.
3. Data and training: the stream of tokens with chapter 08's share of domain text, the training
   loop with its guard, snapshots that continue exactly, bits per byte per window, and the
   recorded runs. The replay test is green.
4. The model's new options: normalized queries and keys, the logit cap, grouped-query and
   latent attention, the mixture of experts with its balancing bias, interpolated positions.
   The model tests are green, and chapters 07 and 08 are unchanged.
5. Scaling: parameters and FLOPs per token, IsoFLOP valleys, the power fit and the parametric
   law, and the plan of every recorded run.
6. Context and CORE: the loss by position, the copy test and chapter 02's recall test for a
   base model, and the CORE benchmark with nanochat's prompts.
7. The GPU path and the readout: tokenizer and shards for the GPU run, the distributed trainer
   with checkpoints, the measurements of the lessons. The checkpoint is green.

This script is the acceptance run at the end: the optimizer on a matrix, the recorded runs of
every lesson with their paired intervals, the scaling fit, the loss by position at long contexts, and the
GPU run's result if it has been recorded.

    uv run python act-2-a-model-of-our-own/09-pretraining/lessons/09-build-the-pretraining-stack.py

Everything runs on a CPU from the recordings. Training the CPU runs again needs four cores:
``uv run python scripts/train_chapter09.py`` (one run per core); the GPU runs need the workflow
*Train on GCP* (`docs/gcp-and-costs.md`).

Exercise: the WSD branches continue from a snapshot of the long run. Predict, before running
anything, what goes wrong if the optimizer's state is not part of the snapshot (only the
weights are restored), and in which of the logged numbers it shows first; then continue the
tiny run of ``opt-muon-0.02`` from its snapshot both ways and compare the training losses with
the uninterrupted run. The references are the tests ``test_snapshots_continue_exactly`` and
``test_the_schedule_still_reaches_the_optimizer_after_loading_its_state`` in
``tests/test_pretrain.py``: the second one guards a bug of exactly this kind, which the logged
learning rate did not show.
"""

from __future__ import annotations

import numpy as np
import torch

from lab.core.stats import share
from lab.pretrain import examples as ex
from lab.pretrain import muon, runs, scaling
from lab.pretrain import train as T


def show_optimizer() -> None:
    print("Step 2: Newton-Schulz on a skewed matrix\n")
    torch.manual_seed(0)
    g = torch.randn(512, 128) @ torch.diag(torch.logspace(0, -1.5, 128))
    s = torch.linalg.svdvals(muon.newton_schulz(g))
    print(f"  singular values after five steps: {s.min():.2f} to {s.max():.2f}\n")


def show_runs() -> None:
    print("Step 3: the recorded runs\n")
    planned = runs.plan()
    done = [name for name in planned if T.exists(name)]
    print(f"  recorded: {len(done)} of {len(planned)}")
    for name in done:
        rec = T.load(name)
        if rec.meta.get("status") != "finished":
            print(f"  {name}: {rec.meta.get('status')}")
    base = ex.record("base-s0")
    pairs = {
        "Muon - AdamW (best of each)": (
            ex.best(ex.optimizer_sweep()["Muon"])[1],
            ex.best(ex.optimizer_sweep()["AdamW"])[1],
        ),
        "mixture - dense": (ex.record("moe-s0"), base),
        "GQA - MHA": (ex.record("attn-gqa-s0"), base),
        "MLA - MHA": (ex.record("attn-mla-s0"), base),
        "seed 1 - seed 0": (ex.record("base-s1"), base),
    }
    for label, (a, b) in pairs.items():
        print(f"  {label:<28} {ex.paired(a, b)} bits per byte")
    print()


def show_scaling() -> None:
    print("Step 5: the lab's scaling law\n")
    valleys = ex.valleys()
    for v in valleys:
        print(f"  {v.budget:.0e} FLOPs: best N {v.n_opt:,.0f}")
    exponent, _ = scaling.power_fit([v.budget for v in valleys], [v.n_opt for v in valleys])
    print(f"  N_opt grows as C^{exponent:.2f}\n")


def show_context() -> None:
    print("Step 6: the loss by position at 1,024 tokens, and recall\n")
    recall = ex.recall_table()
    for name, entry in ex.context_table().items():
        p = np.array(entry["positions"]["1024"])
        rise, low, high = ex.mean_interval(p[:, -2:].mean(1) - p[:, :2].mean(1))
        last = recall[name][-1]
        print(
            f"  {name:<14} last quarter - first {rise:+.2f} ({low:+.2f} to {high:+.2f}) bits per token;"
            f" recall {share(last['hits'], last['n'])}"
        )
    print()


def main() -> None:
    show_optimizer()
    show_runs()
    show_scaling()
    show_context()


if __name__ == "__main__":
    main()
