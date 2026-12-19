"""Exercise 05.3: where the environment carries a signal.

A task carries a signal for ranking agents, and for training with groups of attempts, only if
its attempts disagree. Per provider, each task has two trials; pooled, six. Counted per provider
and level, Haiku and GPT have mixed outcomes on almost no task: they solve nearly everything, and
the few failures repeat. Gemini Flash-Lite has mixed or failing tasks at every level from 2 on.
For the two strong models the environment is near its ceiling; for Flash-Lite, and for a model
of its strength, it lies in the useful range.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex03_mixed_outcomes.py
"""

from __future__ import annotations

from lab.evals import examples as ex


def main() -> None:
    mixed_by = {}
    for p in ex.PROVIDERS:
        row = []
        for level in ex.LEVELS:
            trials = ex.trials(ex.by_level(ex.env_runs(p), level))
            mixed = sum(0 < sum(o) < len(o) for o in trials.values())
            never = sum(sum(o) == 0 for o in trials.values())
            row.append(f"L{level}: mixed {mixed:>2}, never {never:>2} of {len(trials)}")
        mixed_by[p] = sum(0 < sum(o) < len(o) for o in ex.trials(ex.env_runs(p)).values())
        print(f"{p:<10}" + "  ".join(row))
    print("tasks with mixed outcomes, two trials:", mixed_by)
    assert mixed_by["gemini"] > max(mixed_by["anthropic"], mixed_by["openai"])


if __name__ == "__main__":
    main()
