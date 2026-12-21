"""Exercise 05.1: the failure modes of chapter 04, per provider.

Lesson 05.1 sorts the failures of the raw API, the static prompt and the subagent into kinds,
pooled over the providers. Split by provider, each kind belongs mostly to one of them: the wrong
decisions of the raw API are Gemini's arithmetic, the extra writes of the static prompt are
OpenAI's escalations, and the unrequested actions of the subagent are Anthropic's. A pooled count
hides that a failure mode is a property of the pair of model and design, which is why the reading
step looks at traces per provider before it names a cause.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex01_modes_by_provider.py
"""

from __future__ import annotations

from collections import Counter

from lab.agent import examples as a4
from lab.evals.trace import failure_mode, writes_of

DESIGNS = ("raw", "static", "subagent")


def main() -> None:
    table: dict[str, Counter] = {}
    for d in DESIGNS:
        for p in a4.PROVIDERS:
            modes = Counter()
            for r in a4.runs(p, d):
                m = failure_mode(
                    r.task.kind, r.task.expected, writes_of(r.tool_trace), [r.task.ticket]
                )
                if m != "ok":
                    modes[m] += 1
            table[f"{d}/{p}"] = modes
            print(f"{d:<9}{p:<10}{sum(modes.values()):>3} failed  {dict(modes)}")
    for d in DESIGNS:
        counts = {p: sum(table[f"{d}/{p}"].values()) for p in a4.PROVIDERS}
        top = max(counts, key=counts.get)
        assert counts[top] >= 0.6 * sum(counts.values()), (d, counts)


if __name__ == "__main__":
    main()
