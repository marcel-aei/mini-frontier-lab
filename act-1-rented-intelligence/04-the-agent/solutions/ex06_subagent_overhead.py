"""Solution to exercise 04.6: what the subagent's own requests cost.

The subagent of lesson 04.6 keeps the main context small: the main agent's longest request is
about as long as with skills. Its price is in requests the main agent never sees. Per task, the
main agent calls ``consult`` about once or twice, and every consultation runs a loop of its own
(skills, search, an answer) of three to five requests. Those requests carry a quarter to a third
of the task's prompt tokens; the main agent's own steps around each consultation add the rest,
and the task reads 40 to 90 percent more than with skills loaded by the main agent itself. A
small main context is no evidence of a cheap design; the total says what it costs.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex06_subagent_overhead.py
"""

from __future__ import annotations

import numpy as np

from lab.agent import examples as ex


def main() -> None:
    for p in ex.PROVIDERS:
        sub = ex.runs(p, "subagent")[: 2 * len(ex.tasks())]
        skills = ex.runs(p, "skills")[: 2 * len(ex.tasks())]
        consults = np.mean([sum(n == "consult" for n, _ in r.tool_trace) for r in sub])
        requests = np.mean([len(r.sub_responses) for r in sub])
        sub_tokens = sum(x.usage.prompt_tokens for r in sub for x in r.sub_responses)
        total = sum(r.total_usage.prompt_tokens for r in sub)
        total_skills = sum(r.total_usage.prompt_tokens for r in skills)
        peak = np.mean([r.peak_prompt_tokens for r in sub])
        peak_skills = np.mean([r.peak_prompt_tokens for r in skills])
        extra = total / total_skills - 1
        print(
            f"{p:<10}consults per task {consults:.1f}, subagent requests per task {requests:.1f}; "
            f"subagent's share of prompt tokens {sub_tokens / total:.0%}; "
            f"longest main context {peak:,.0f} against {peak_skills:,.0f} with skills; "
            f"all prompt tokens {extra:+.0%} against skills"
        )
        assert requests > consults > 0
        assert 0.2 < sub_tokens / total < 1
        assert 0.3 < extra < 1.0


if __name__ == "__main__":
    main()
