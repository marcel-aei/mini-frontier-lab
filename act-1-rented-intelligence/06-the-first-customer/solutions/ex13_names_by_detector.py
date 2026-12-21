"""Exercise 06.13: which names each detector catches, by how the request writes them.

Rules, the model with ``repeat`` and both together, at the model's default threshold, on the 3,000
installer batches: names caught per form. Where does the model alone fall behind the rules, and
where do the two miss different names, so that the union gains on both?

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex13_names_by_detector.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.gateway import examples as gx


def main() -> None:
    forms = {name: gx.names_by_form(gx.ner_results(name)) for name in gx.DETECTORS}
    for form in forms["rules"]:
        print(f"{form:<18}" + "  ".join(f"{d} {share(*forms[d][form]):<24}" for d in gx.DETECTORS))
    behind = [f for f in forms["rules"] if forms["model"][f][0] < forms["rules"][f][0]]
    gain = [
        f
        for f in forms["rules"]
        if forms["rules + model"][f][0] > max(forms["rules"][f][0], forms["model"][f][0])
    ]
    print(f"\nmodel behind the rules: {behind}")
    print(f"union above both: {gain}")
    assert behind and gain


if __name__ == "__main__":
    main()
