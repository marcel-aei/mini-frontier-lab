"""Solution to exercise 03.2: train the two-tower model with hard negatives.

With random batches most negatives are easy: a question about a warranty is pushed away from a
firmware note or a bulletin, which it would never match anyway. Grouping the pairs by the heading
of their chunk puts the thirty "Warranty and returns" sections of thirty products into one batch,
so the model has to learn what distinguishes them: the product's name. ``TwoTower.fit`` takes one
group key per pair for this.

Both models train on the same pairs, with the same seed and the same number of steps; only the
composition of the batches differs. All numbers are measurements on the 220 test questions,
without any API call.

The result is a negative one, and it is instructive. Hard negatives do not raise recall here
(121 against 112 of 220, inside the intervals), and code questions get worse. Hard negatives fix
one kind of error: the model confuses near misses. That error is already gone: with titled chunks
the random batches reach 50 of 50 scoped questions, because the product name in the title is easy
to learn. The remaining errors are of other kinds: codes carry no meaning, and new wording was
never seen. Batches made only of near misses also lose the easy contrasts that teach the coarse
structure (a code question belongs to an error section). Practice mixes one or a few mined hard
negatives into otherwise random batches, and mines them where the model actually confuses chunks:
look at the errors first, then choose the negatives.

    uv run python act-1-rented-intelligence/03-search/solutions/ex02_hard_negatives.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.customer import make_customer
from lab.search import examples as ex
from lab.search.metrics import by_kind, recall_at_k
from lab.search.twotower import TwoTower

KINDS = ("code", "symptom", "scoped", "paraphrase", "bulletin")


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


def main() -> None:
    pairs, groups = pairs_and_groups()
    print(f"{len(pairs)} training pairs, {len(set(groups))} groups")
    questions = ex.questions()
    models = {
        "random batches": TwoTower(seed=0).fit(pairs),
        "hard negatives": TwoTower(seed=0).fit(pairs, groups=groups),
    }
    results = {}
    for name, model in models.items():
        rankings = ex.rank_dense_with(model, "titled")
        results[name] = (recall_at_k(questions, rankings), by_kind(questions, rankings))
        total, kinds = results[name]
        print(f"\n{name}: final loss {model.losses[-1]:.2f}, recall@10 {share(*total)}")
        for kind in KINDS:
            print(f"  {kind:<11}{share(*kinds[kind])}")
    # The loss is not comparable: hard batches are harder to separate by construction.
    print("\nThe final losses are not comparable: a batch of near misses has a higher loss.")
    random_found = results["random batches"][0][0]
    hard_found = results["hard negatives"][0][0]
    print(f"difference in recall@10: {hard_found - random_found:+d} of {len(questions)} questions")
    assert all(kinds["scoped"][0] == kinds["scoped"][1] for _, kinds in results.values())
    assert (
        results["random batches"][0][0]
        == recall_at_k(questions, ex.rank_dense_with(ex.two_tower(), "titled"))[0]
    )


if __name__ == "__main__":
    main()
