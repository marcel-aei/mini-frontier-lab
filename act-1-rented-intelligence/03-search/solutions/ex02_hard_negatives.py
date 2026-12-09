"""Solution to exercise 03.2: train the two-tower model with hard negatives.

With random batches most negatives are easy: a question about a warranty is pushed away from a
firmware note or a bulletin, which it would never match anyway. Grouping the pairs by the heading
of their chunk puts the thirty "Warranty and returns" sections of thirty products into one batch,
so that every negative is a near miss. ``TwoTower.fit`` takes one group key per pair for this.

Three variants, each trained with five seeds on the same pairs and for the same number of steps:

* ``random``: random batches, as in the lesson.
* ``hard``: batches grouped by heading.
* ``hard, masked``: the same, but a chunk that occurs twice in a batch (several questions about
  the same section) is not counted as a negative of itself. Grouped batches contain several times
  more of these false negatives than random ones; the script counts them.

What the measurement shows (recall@10 on the 220 test questions, no API call):

* No measurable effect on the total. Across seeds the two variants overlap, and which one wins
  changes with the seed. One seed would have told a story either way.
* A consistent shift between kinds of question: hard negatives find more symptoms and fewer error
  codes, in every seed.
* Masking the false negatives does not bring the codes back, so they are not the cause.

Why the codes suffer is a hypothesis, not a measurement: the test company's codes never occur in
training, so a code question can only be matched through "error" and the product's name. Batches
of nothing but error sections teach the model to separate them by their descriptions, which a
code question does not contain.

What carries over to practice: hard negatives move recall between kinds of question rather than
adding it for free; judge them per kind and over several seeds; mask false negatives. The size of
the shift belongs to this generator.

    uv run python act-1-rented-intelligence/03-search/solutions/ex02_hard_negatives.py
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from lab.customer import make_customer
from lab.search import examples as ex
from lab.search.metrics import hits
from lab.search.twotower import TwoTower

KINDS = ("code", "symptom", "scoped", "paraphrase", "bulletin")
SEEDS = (0, 1, 2, 3, 4)
BATCH = 128


def pairs_and_groups() -> tuple[list[tuple[str, str]], list[str]]:
    pairs, groups = [], []
    for seed in ex.TRAIN_SEEDS:
        company = make_customer(seed)
        for questions in company.all_questions("train").values():
            for q in questions:
                chunk = company.chunk(q.gold[-1])
                pairs.append((q.text, chunk.titled))
                # Error sections are headed "Error E-xxx"; group them as one heading.
                groups.append(chunk.heading.split(" E-")[0])
    return pairs, groups


def false_negatives(pairs, groups, grouped: bool, seed: int = 0) -> int:
    """Rows per epoch whose chunk occurs again in the same batch (same order as ``fit``)."""
    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(len(pairs))
    if grouped:
        keys = sorted(set(groups))
        rank = dict(zip(keys, rng.permutation(len(keys)), strict=True))
        order = order[np.argsort([rank[groups[i]] for i in order], kind="stable")]
    count = 0
    for start in range(0, len(order) - BATCH + 1, BATCH):
        seen = Counter(pairs[i][1] for i in order[start : start + BATCH])
        count += sum(n - 1 for n in seen.values() if n > 1)
    return count


def main() -> None:
    pairs, groups = pairs_and_groups()
    print(f"{len(pairs)} training pairs, {len(set(groups))} groups")
    print(
        f"false negatives per epoch: random {false_negatives(pairs, groups, False)}, "
        f"grouped {false_negatives(pairs, groups, True)}"
    )
    questions = ex.questions()
    variants = {
        "random": {},
        "hard": {"groups": groups},
        "hard, masked": {"groups": groups, "mask_false_negatives": True},
    }
    found = {name: [] for name in variants}
    by_kind = {name: Counter() for name in variants}
    for seed in SEEDS:
        for name, options in variants.items():
            model = TwoTower(seed=seed).fit(pairs, **options)
            h = hits(questions, ex.rank_dense_with(model, "titled"))
            found[name].append(h)
            by_kind[name].update(q.kind for q, hit in zip(questions, h, strict=True) if hit)

    n = len(questions)
    print(f"\nrecall@10 on titled chunks, found of {n} per seed")
    for name in variants:
        totals = [sum(h) for h in found[name]]
        print(f"  {name:<13}{totals}  mean {np.mean(totals):.0f}")
    print("\npaired per seed: questions found only by random / only by hard")
    for seed, (a, b) in zip(SEEDS, zip(found["random"], found["hard"], strict=True), strict=True):
        only_a = sum(x and not y for x, y in zip(a, b, strict=True))
        only_b = sum(y and not x for x, y in zip(a, b, strict=True))
        print(f"  seed {seed}: {only_a} / {only_b}")
    per_kind = Counter(q.kind for q in questions)
    print(f"\nfound per kind, summed over {len(SEEDS)} seeds")
    print(f"  {'':<13}" + "".join(f"{k:>11}" for k in KINDS))
    for name in variants:
        cells = "".join(f"{by_kind[name][k]:>5} of {len(SEEDS) * per_kind[k]:<3}" for k in KINDS)
        print(f"  {name:<13}{cells}")

    assert all(by_kind[v]["scoped"] == len(SEEDS) * per_kind["scoped"] for v in variants)
    assert by_kind["hard"]["code"] < by_kind["random"]["code"]
    assert by_kind["hard, masked"]["code"] < by_kind["random"]["code"]  # not the false negatives
    assert by_kind["hard"]["symptom"] > by_kind["random"]["symptom"]


if __name__ == "__main__":
    main()
