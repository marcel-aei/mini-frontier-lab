"""Contextual retrieval: give every chunk the context its document gives it.

A section that says "The manufacturer's warranty covers 5 years" is useless to search when thirty
manuals contain the same sentence with different numbers: only the document says which product it
belongs to. Two ways to put that context into the chunk before it is indexed:

* ``titled``: the document's title in front of the section. Free, and enough when the title
  names what the section is about.
* ``contextualize``: a model reads the whole document and writes one or two sentences that
  situate the section. Costs one call per chunk, and also works when the title says nothing.

The idea and the prompt follow Anthropic's write-up of contextual retrieval (2024); see the
chapter's atlas. The indexed text is the context followed by the section.
"""

from __future__ import annotations

from collections.abc import Sequence

from lab.clients.base import LLMClient, Message, Response
from lab.customer import Chunk, Customer

CONTEXT_PROMPT = """<document>
{document}
</document>

Here is a section of the document above:

<section>
{section}
</section>

Write a short context of one or two sentences that situates this section within the document, so
that a search engine can find the section. Name the product, document or process it belongs to.
Answer with the context only."""


def context_request(customer: Customer, chunk: Chunk) -> list[Message]:
    document = customer.document(chunk.doc_id).text
    return [Message.user(CONTEXT_PROMPT.format(document=document, section=chunk.plain))]


def contextualize(
    client: LLMClient, customer: Customer, chunks: Sequence[Chunk] | None = None
) -> tuple[dict[str, str], list[Response]]:
    """One model call per chunk. Returns the context per chunk id and the responses (for cost)."""
    contexts, responses = {}, []
    for chunk in customer.chunks if chunks is None else chunks:
        response = client.complete(context_request(customer, chunk), max_tokens=300)
        contexts[chunk.id] = response.text.strip()
        responses.append(response)
    return contexts, responses


def with_context(chunk: Chunk, context: str) -> str:
    return f"{context}\n{chunk.plain}"
