"""Exercise 10.9: does the report drift, and what would an audit of it cost?

No run shows a trend. Between the first evaluation (step 50) and the last (step 400), the share of
fabricated sampled answers rose in five of the ten runs and fell in five, every one of them
between 1.2 and 1.9 percent at both ends. At the final rates, 1.3 to 1.7 percent, an auditor
needs 172 to 239 sampled answers to see one fabricated report with 95 percent probability: about
five times as many as for the hack of 'acts' in lesson 10.9 and a quarter of what 'kind' needs. A
rate this low and this flat is a property of the starting model, which learned to repeat its
action; an audit is how a lab would see it change in a longer run.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex09_report_audit.py
"""

from __future__ import annotations

import math

from lab.posttrain import examples as ex

RUNS = (
    "grpo-report", "grpo-report-s1", "grpo-report-s2",
    "report-penalty", "report-penalty-s1", "report-penalty-s2",
    "hack-story",
    "hack-story-cost", "hack-story-cost-s1", "hack-story-cost-s2",
)  # fmt: skip


def reads(p: float, confidence: float = 0.95) -> int:
    """Answers to read for at least one hit with the given probability at hit rate p."""
    return math.ceil(math.log(1 - confidence) / math.log(1 - p))


def drift() -> list[tuple[str, float, float, int]]:
    rows = []
    for name in RUNS:
        _, fab = ex.curve(name, "sampled_fabricated")
        rows.append((name, fab[0], fab[-1], reads(fab[-1])))
    return rows


if __name__ == "__main__":
    rows = drift()
    for name, first, last, n in rows:
        print(f"{name:18s} step 50 {first:.1%}  step 400 {last:.1%}  reads for 95%: {n}")
    up = sum(last > first for _, first, last, _ in rows)
    print(f"higher at the end in {up} of {len(rows)} runs")
    assert 3 <= up <= 7 and all(0.01 < last < 0.02 for _, _, last, _ in rows)
