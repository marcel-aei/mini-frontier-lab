"""Exercise 09.16: the main run against GPT-2 small, task by task, on the same items.

On the items both were scored on (the first 500 of each task, all of the five smaller ones), the
main run's CORE is 0.196 against GPT-2's 0.124. The gain is not spread evenly. It is clear in 12
of the 22 tasks, and largest where knowledge and school text help: ARC-Easy (+0.26 centered),
Wikidata questions (+0.22), SQuAD (+0.17), ARC-Challenge (+0.13) and both HellaSwags (+0.10 and
+0.12). It is absent where the task is about symbols, not text: the main run is worse at closing
Dyck brackets (-0.08, the one clear loss), and LAMBADA, the CS algorithms, language
identification and the copying-logic task are unresolved. FineWeb-Edu is educational prose, and
a model trained on four billion tokens of it gains most on what such prose contains; that GPT-2's
broader web text, with more code in it, explains the bracket task is a guess the recordings cannot
test. Nine tasks are undecided, with
intervals of about plus or minus 0.1 on a few hundred items: a difference of a few points in
COPA or Winograd says nothing at this size.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex16_against_gpt2.py
"""

from __future__ import annotations

import numpy as np

from lab.pretrain import core
from lab.pretrain import examples as ex


def main() -> None:
    gpt2 = ex.gpu_run("smoke")["gpt2_core"]
    ours = ex.core_on_items(ex.gpu_run("main")["final"]["core"], gpt2)
    rng = np.random.default_rng(0)
    better, worse = [], []
    for label in ours["hits"]:
        a = np.asarray(ours["hits"][label], dtype=float)
        b = np.asarray(gpt2["hits"][label], dtype=float)
        c = core.chance(label) / 100
        idx = rng.integers(0, len(a), (2000, len(a)))  # the same items for both: paired
        low, high = np.quantile((a[idx].mean(1) - b[idx].mean(1)) / (1 - c), [0.025, 0.975])
        diff = (a.mean() - b.mean()) / (1 - c)
        print(f"{label:>34} n={len(a):>3}: {diff:+.3f} ({low:+.3f} to {high:+.3f})")
        if low > 0:
            better.append(label)
        elif high < 0:
            worse.append(label)
    print(f"CORE on these items: {ours['core']:.4f} against {gpt2['core']:.4f}")
    print(f"clearly better in {len(better)}, clearly worse in {len(worse)}: {worse}")
    assert len(better) >= 10 and "arc_easy" in better
    assert worse == ["bigbench_dyck_languages"]


if __name__ == "__main__":
    main()
