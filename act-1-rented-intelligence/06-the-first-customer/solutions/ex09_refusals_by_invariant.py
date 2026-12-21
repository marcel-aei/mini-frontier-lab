"""Exercise 06.9: which invariants the guard enforces, per model.

On every recorded episode of the chapter (gate, pilot and suite of the small models): per model,
the writes the guard refuses in failed episodes, counted by the invariant they break, and the
failure modes of the failed episodes it lets through. A guard that refuses mostly one kind of
write for one model says where that model's actions go wrong; a model whose failures are all let
through fails by leaving steps out.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex09_refusals_by_invariant.py
"""

from __future__ import annotations

from collections import Counter

from lab.gateway import examples as gx


def main() -> None:
    rows = gx.guard_rows()
    refused_by = {}
    for model in gx.SMALL.values():
        failed = [r for r in rows if r.model == model and not r.passed]
        refused = Counter(x for r in failed for x in r.blocked)
        through = Counter(m for r in failed if not r.blocked for m in r.modes)
        refused_by[model] = refused
        print(f"{model} ({len(failed)} failed episodes)")
        print(f"  refused:      {dict(refused.most_common())}")
        print(f"  let through:  {dict(through.most_common())}")
    assert not refused_by["claude-haiku-5-5"]
    assert sum(refused_by["gemini-3.5-flash-lite"].values()) > sum(
        refused_by["gpt-6-luna"].values()
    )


if __name__ == "__main__":
    main()
