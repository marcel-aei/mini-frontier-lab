"""Solution to exercise 04.3: the cost per task of each design, with and without caching.

Every request of a task starts with the same prefix: system prompt, tool definitions and the
task. With prompt caching the first request writes that prefix to the cache and every later
request reads it, at a tenth of the input price or less (``lab.core.cost``). The prefix is
estimated as the prompt of the first request of each run; everything after it is billed as
input. This is a calculation from the recorded token counts, not a measurement of a cached run.
Providers only cache prefixes above a minimum length (for example 1,024 tokens), so the short
prefixes of the skills and subagent designs may not be cached at all; the calculation ignores
that, which favours them less than it seems, since they have little to cache.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex03_context_cost.py
"""

from __future__ import annotations

from statistics import mean

from lab.agent import examples as ex
from lab.core.cost import price_for

DESIGNS = ("static", "skills", "subagent")


def cached_cost(run) -> float:
    """USD of a run if the prefix of its first request were cached for the later ones."""
    responses = run.responses
    prefix = responses[0].usage.prompt_tokens
    total = 0.0
    for i, r in enumerate(responses):
        p = price_for(r.model)
        prompt, out = r.usage.prompt_tokens, r.usage.output_tokens
        if i == 0:
            total += prefix * p.cache_write + out * p.output
        else:
            shared = min(prefix, prompt)
            total += shared * p.cache_read + (prompt - shared) * p.input + out * p.output
    sub = sum(r.cost_usd for r in run.sub_responses)
    return total / 1e6 + sub


def main() -> None:
    for provider in ex.PROVIDERS:
        print(provider)
        plain, cached = {}, {}
        for design in DESIGNS:
            runs = ex.runs(provider, design)[: 2 * len(ex.tasks())]
            plain[design] = mean(r.cost_usd for r in runs) * 100
            cached[design] = mean(cached_cost(r) for r in runs) * 100
            print(
                f"  {design:<9} {plain[design]:.4f} ct per task, with caching {cached[design]:.4f} ct"
            )
        assert cached["static"] < plain["static"]
        order = sorted(DESIGNS, key=plain.get)
        order_cached = sorted(DESIGNS, key=cached.get)
        print(f"  cheapest first: {', '.join(order)}; with caching: {', '.join(order_cached)}")
        print(
            f"  static with caching costs {cached['static'] / plain['skills']:.1f} times skills without"
        )
        print()


if __name__ == "__main__":
    main()
