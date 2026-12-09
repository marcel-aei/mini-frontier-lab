"""Solution to exercise 04.3: the cost per task of each design, with and without caching.

Every request of a task starts with the same prefix: system prompt, tool definitions and the
task. With prompt caching the first request writes that prefix to the cache and every later
request reads it, at a tenth of the input price or less (``lab.core.cost``). The prefix is
estimated as the prompt of the first request of each run; everything after it is billed as
input. This is a calculation from the recorded token counts, not a measurement of a cached run.
Providers only cache prefixes above a minimum length (for example 1,024 tokens), so the short
prefixes of the skills and subagent designs may not be cached at all; the calculation ignores
that, which favours them less than it seems, since they have little to cache.

Both columns are calculated from the token counts, so neither depends on what the provider did.
The billed cost of the recorded runs is printed next to them. Anthropic caches only on request, so
billed equals the plain column. OpenAI and Gemini cache long prefixes on their own, and across
tasks, not only within one: the static prompt is the same for every task, so in the recorded runs
OpenAI read 99 percent of the static design's prompt tokens from the cache (98 percent already in
the first request of a task) and Gemini 57 percent. The billed cost can therefore fall below the
cached column, which assumes a fresh cache per task.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex03_context_cost.py
"""

from __future__ import annotations

from dataclasses import replace
from statistics import mean

from lab.agent import examples as ex
from lab.core.cost import price_for

DESIGNS = ("static", "skills", "subagent")


def plain_cost(run) -> float:
    """USD of a run with every prompt token billed at the full input price."""
    total = 0.0
    for r in [*run.responses, *run.sub_responses]:
        p = price_for(r.model)
        total += r.usage.prompt_tokens * p.input + r.usage.output_tokens * p.output
    return total / 1e6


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
    return total / 1e6 + plain_cost(replace(run, responses=[]))


def main() -> None:
    for provider in ex.PROVIDERS:
        print(provider)
        plain, cached = {}, {}
        for design in DESIGNS:
            runs = ex.runs(provider, design)[: 2 * len(ex.tasks())]
            plain[design] = mean(plain_cost(r) for r in runs) * 100
            cached[design] = mean(cached_cost(r) for r in runs) * 100
            billed = mean(r.cost_usd for r in runs) * 100
            print(
                f"  {design:<9} {plain[design]:.4f} ct per task, with caching"
                f" {cached[design]:.4f} ct, billed {billed:.4f} ct"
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
