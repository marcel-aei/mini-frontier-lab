"""Exercise 06.8: the new cases of the pilot, per model, before and after the rules.

The flywheel ran 24 fresh tasks per new case on the signed workflows and again on the version
with D5 and D6. Per model and case: tasks solved before and after. A case with 24 of 24 shows no
error, but bounds the failure rate only below about 12 percent; how many clean tasks per case
would bound it below 1 percent?

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex08_new_cases.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.handover import examples as ex
from lab.handover.requirement import runs_needed, upper_bound
from lab.handover.traffic import NEW_CASES


def main() -> None:
    solved = {}
    for p in ex.PROVIDERS:
        print(ex.SMALL[p])
        for case in NEW_CASES:
            cells = []
            for version in ex.FLYWHEEL_VERSIONS:
                rows = [r for r in ex.flywheel_rows(version, p) if r["case"] == case]
                k, n = sum(r["passed"] for r in rows), len(rows)
                solved[p, case, version] = (k, n)
                cells.append(f"{version} {share(k, n)}")
            print(f"  {case:<24}" + "  ".join(cells))
    n = ex.FLYWHEEL_TASKS
    print(f"\n{n} of {n} bounds the failure rate below {upper_bound(0, n):.1%};")
    print(f"72 of 72 (three models pooled) below {upper_bound(0, 3 * n):.1%};")
    print(f"below 1 percent takes {runs_needed(0.99)} clean tasks per case")
    changed = {c for (p, c, v), (k, m) in solved.items() if k < m}
    assert changed == {"reopened"}, changed
    assert all(solved[p, "reopened", "v2"] == (n, n) for p in ex.PROVIDERS)


if __name__ == "__main__":
    main()
