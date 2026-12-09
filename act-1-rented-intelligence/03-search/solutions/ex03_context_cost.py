"""Solution to exercise 03.3: what model-written contexts cost for long manuals.

Assumptions: 30 manuals of 20,000 tokens with 60 sections each, so 1,800 calls. Each call sends
the whole manual, the instructions (about 80 tokens) and the section (20,000 / 60, about 333
tokens), and receives a context of about 50 tokens. The model is ``claude-haiku-5-5`` with the
prices of ``lab.core.cost``. Everything here is a calculation, not a measurement.

With prompt caching the manual is a prefix shared by all 60 calls for that manual: the first
call writes it to the cache (at 1.25 times the input price), the other 59 read it (at a tenth of
the input price). This works because ``CONTEXT_PROMPT`` puts the document first and the section
after it; with the section first, no two calls would share a prefix.

Why caching does not apply to the synthetic documents: a prefix is only cached from a minimum
length, 512 tokens for Claude Haiku 5.5 (4,096 for Haiku 4.5) according to Anthropic's prompt
caching documentation. The synthetic documents are shorter than that, and a document of 4 to 12
sections would gain little even if they were not.

    uv run python act-1-rented-intelligence/03-search/solutions/ex03_context_cost.py
"""

from __future__ import annotations

from lab.clients.fake import approx_tokens
from lab.core.cost import price_for
from lab.search import examples as ex
from lab.search.contextual import CONTEXT_PROMPT

MODEL = "claude-haiku-5-5"
MANUALS, DOC_TOKENS, SECTIONS, OUTPUT = 30, 20_000, 60, 50
MIN_CACHEABLE = 512  # Claude Haiku 5.5, Anthropic prompt caching documentation


def costs(instructions: int) -> tuple[float, float]:
    """USD for all manuals, without and with the manual as a cached prefix."""
    p = price_for(MODEL)
    section = DOC_TOKENS // SECTIONS
    calls = MANUALS * SECTIONS
    rest = instructions + section  # not shared between calls
    plain = calls * ((DOC_TOKENS + rest) * p.input + OUTPUT * p.output) / 1e6
    per_manual = (
        DOC_TOKENS * p.cache_write  # first call writes the prefix
        + (SECTIONS - 1) * DOC_TOKENS * p.cache_read  # the others read it
        + SECTIONS * (rest * p.input + OUTPUT * p.output)
    ) / 1e6
    return plain, MANUALS * per_manual


def main() -> None:
    instructions = approx_tokens(CONTEXT_PROMPT.format(document="", section=""))
    plain, cached = costs(instructions)
    calls = MANUALS * SECTIONS
    print(f"{calls} calls, instructions about {instructions} tokens (calculation)")
    print(f"without caching: {plain:.2f} USD, {100 * plain / calls:.3f} cents per section")
    print(f"with caching:    {cached:.2f} USD, {100 * cached / calls:.3f} cents per section")
    print(f"caching saves {1 - cached / plain:.0%}")

    contexts, responses = ex.contexts()
    measured = sum(r.cost_usd for r in responses)
    print(f"\nmeasured on the synthetic customer: {measured:.4f} USD for {len(responses)} chunks,")
    print(f"{100 * measured / len(responses):.4f} cents per chunk")
    docs = {ex.customer().chunk(cid).doc_id for cid in contexts}
    sizes = sorted(approx_tokens(ex.customer().document(d).text) for d in docs)
    below = sum(s < MIN_CACHEABLE for s in sizes)
    print(
        f"synthetic documents: {sizes[0]} to {sizes[-1]} tokens (estimate), median "
        f"{sizes[len(sizes) // 2]}; {below} of {len(sizes)} below the minimum of "
        f"{MIN_CACHEABLE} cacheable tokens"
    )
    assert cached < plain / 4


if __name__ == "__main__":
    main()
