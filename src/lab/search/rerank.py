"""Reranking: a model reads the candidates and orders them by how well they answer the question.

Retrieval scores a question and a chunk separately (embeddings) or by shared words (BM25). A
reranker sees both together, like a reader, and can tell that "the unit that stops when the water
pressure is low" is the section about inlet pressure. It is too slow for the whole collection, so
it reorders the top candidates of a cheap retriever: recall@10 after reranking can never exceed
the recall of the candidate list it gets.

Dedicated rerankers are cross-encoders trained for exactly this; here a small chat model does
the job with a listwise prompt, which every provider supports.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from lab.clients.base import LLMClient, Message, Response

RERANK_PROMPT = """Question: {question}

Passages:
{passages}

Which passages help to answer the question? Return the numbers of the {k} most helpful passages,
most helpful first, as JSON like {{"ranking": [3, 1, 2]}}. Answer with the JSON only."""


def rerank_request(question: str, passages: Sequence[str], k: int) -> list[Message]:
    listing = "\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1))
    return [Message.user(RERANK_PROMPT.format(question=question, passages=listing, k=k))]


def parse_ranking(text: str, n: int) -> list[int]:
    """Zero-based positions from the model's JSON; unknown or repeated numbers are skipped."""
    match = re.search(r"\{.*\}", text, re.S)
    try:
        numbers = json.loads(match.group()).get("ranking", []) if match else []
    except (json.JSONDecodeError, AttributeError):
        numbers = []
    out: list[int] = []
    for x in numbers:
        ok = isinstance(x, int | str) and str(x).isdigit() and 1 <= int(x) <= n
        if ok and int(x) - 1 not in out:
            out.append(int(x) - 1)
    return out


def rerank(
    client: LLMClient,
    question: str,
    ids: Sequence[str],
    passages: Sequence[str],
    k: int = 10,
) -> tuple[list[str], Response]:
    """The candidates ``ids`` reordered by the model. Candidates the model leaves out follow in
    their original order, so a bad answer never loses a chunk, it only fails to promote one."""
    response = client.complete(rerank_request(question, passages, k), max_tokens=400)
    order = parse_ranking(response.text, len(ids))
    order += [i for i in range(len(ids)) if i not in order]
    return [ids[i] for i in order], response
