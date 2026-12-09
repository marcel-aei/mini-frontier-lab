"""Solution to exercise 04.5: a change of the lab's code that the tests do not catch.

The mutant swaps the counts in the idf of BM25: ``(f + 0.5) / (n - f + 0.5)`` instead of
``(n - f + 0.5) / (f + 0.5)``. A term that appears in few documents should weigh more; with the
mutant it weighs less. The existing test checks that a rare code ranks a short document first,
which still holds, because the code appears in only one document of the test's collection and
the mutant still gives it a positive weight.

The new test compares the idf of a rare and a common term directly. It fails on the mutant and
passes on the original. Every mutant that survives is a gap in the verifier: a coding agent
trained against these tests could "fix" a bug by introducing this one.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex05_surviving_mutant.py
"""

from __future__ import annotations

from lab.agent.coding import Mutant, Sandbox, run_tests

SURVIVOR = Mutant(
    "bm25-idf",
    "lab/search/bm25.py",
    "math.log(1 + (n - f + 0.5) / (f + 0.5))",
    "math.log(1 + (f + 0.5) / (n - f + 0.5))",
    "rare terms weigh more",
)
NEW_TEST = """
from lab.search import BM25


def test_rare_terms_weigh_more_than_common_ones():
    index = BM25(["a", "b", "c"], ["pump valve", "pump", "pump"])
    assert index.idf["valve"] > index.idf["pump"]
"""


def main() -> None:
    with Sandbox(SURVIVOR) as box:
        passed, out = run_tests(box.root)
        print(
            f"mutant {SURVIVOR.id}: the existing tests {'pass' if passed else 'fail'} "
            f"({out.strip().splitlines()[-1]})"
        )
        assert passed, "the mutant was expected to survive the existing tests"
        (box.root / "tests" / "test_idf.py").write_text(NEW_TEST, "utf-8")
        passed, out = run_tests(box.root)
        print(f"with the new test: {'pass' if passed else 'fail'} ({out.strip().splitlines()[-1]})")
        assert not passed
    with Sandbox(None) as box:
        (box.root / "tests" / "test_idf.py").write_text(NEW_TEST, "utf-8")
        passed, out = run_tests(box.root)
        print(
            f"original code with the new test: {'pass' if passed else 'fail'} "
            f"({out.strip().splitlines()[-1]})"
        )
        assert passed


if __name__ == "__main__":
    main()
