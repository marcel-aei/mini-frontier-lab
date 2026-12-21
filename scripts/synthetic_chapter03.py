"""Generates the synthetic cassettes for chapter 03.

Synthetic servers answer in each provider's JSON format:

* Embeddings are random projections of a text's words plus a few "concept" features: a fault's
  title and the customers' descriptions of it share a concept, and so do a policy sentence and
  the questions about it. That imitates what a trained embedding model does, much too well.
* Contexts name the document's title and, where the document names one, the product.
* The reranker scores passages with the synthetic embedding and prefers passages that name the
  product of the question.
* Answers come from the ground truth, but only if the answering section is in the prompt; the
  agent searches for the error code first and then for the product it finds. The agent without
  an index greps for the error code or the longest word of the question and reads the first
  document that matches.

Token counts are estimated and latencies generated. Every cassette carries ``"synthetic": true``.
Real responses replace these files via the workflow *Record fixtures* (chapter 03).
Called from ``scripts/make_synthetic_fixtures.py``.
"""

from __future__ import annotations

import itertools
import json
import re
import sys
import zlib
from functools import cache

import numpy as np

from lab.clients.base import HttpRequest, Text, ToolCall
from lab.clients.fake import approx_tokens
from lab.clients.recorder import RecordingTransport
from lab.core.config import FIXTURES_DIR
from lab.core.cost import DEFAULT_MODELS
from lab.customer.texts import FAULTS, POLICY_FACTS
from lab.search import examples as ex
from lab.search.contextual import CONTEXT_PROMPT
from lab.search.text import tokenize

OUT = FIXTURES_DIR / "03"
LATENCY = {"anthropic": (0.45, 180.0), "openai": (0.35, 220.0), "gemini": (0.30, 250.0)}
META = {
    "synthetic": True,
    "note": "Same format as the real API; content, tokens and latency are synthetic. "
    "Record real responses with the workflow 'Record fixtures', chapter 03.",
}
ids = itertools.count(1)

# --- synthetic embeddings ---------------------------------------------------------------------

CONCEPTS: list[tuple[str, tuple[str, ...]]] = [
    (f"fault:{f.key}", (f.title.lower(), *(s.lower() for s in f.symptoms))) for f in FAULTS
] + [
    (f"fact:{f.key}", (f.sentence.split("{v}")[0].lower(), *(q.lower() for q in f.questions)))
    for f in POLICY_FACTS
]


@cache
def _direction(feature: str, dims: int, salt: int) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(f"{salt}:{feature}".encode()))
    return rng.normal(size=dims)


def synthetic_vector(text: str, dims: int, salt: int, concept_weight: float) -> list[float]:
    low = text.lower()
    v = np.zeros(dims)
    for token in tokenize(text):
        v += _direction(token, dims, salt)
    for name, phrases in CONCEPTS:
        if any(p and p in low for p in phrases):
            v += concept_weight * np.sqrt(len(tokenize(text)) + 1) * _direction(name, dims, salt)
    v /= np.linalg.norm(v) or 1.0
    return [round(float(x), 6) for x in v]


class SyntheticEmbedServer:
    def __init__(self, provider: str):
        self.provider = provider
        self.salt, self.weight = (1, 1.0) if provider == "openai" else (2, 0.8)

    def __call__(self, req: HttpRequest):
        body = req.body
        if self.provider == "openai":
            texts, dims = body["input"], body["dimensions"]
            data = {
                "object": "list",
                "data": [
                    {
                        "object": "embedding",
                        "index": i,
                        "embedding": synthetic_vector(t, dims, self.salt, self.weight),
                    }
                    for i, t in enumerate(texts)
                ],
                "model": body["model"],
                "usage": {
                    "prompt_tokens": sum(approx_tokens(t) for t in texts),
                    "total_tokens": sum(approx_tokens(t) for t in texts),
                },
            }
        else:
            texts = [r["content"]["parts"][0]["text"] for r in body["requests"]]
            dims = body["requests"][0]["embedContentConfig"]["outputDimensionality"]
            data = {
                "embeddings": [
                    {"values": synthetic_vector(t, dims, self.salt, self.weight)} for t in texts
                ]
            }
        return data, 0.2 + len(texts) * 0.004


# --- synthetic chat ----------------------------------------------------------------------------


def _read(provider: str, body: dict) -> tuple[str, list[str], list[str]]:
    """System text, user texts and tool results of a request, in order."""
    users, results = [], []
    if provider == "anthropic":
        system = body.get("system", "")
        system = system if isinstance(system, str) else "".join(b["text"] for b in system)
        for m in body["messages"]:
            content = m["content"]
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            for b in blocks:
                if m["role"] == "user" and b["type"] == "text":
                    users.append(b["text"])
                if b["type"] == "tool_result":
                    results.append(b["content"])
    elif provider == "openai":
        system = body.get("instructions", "")
        for item in body["input"]:
            if item.get("role") == "user":
                users.append(item["content"])
            if item.get("type") == "function_call_output":
                results.append(item["output"])
    else:
        system = "".join(p["text"] for p in body.get("systemInstruction", {}).get("parts", []))
        for c in body["contents"]:
            for p in c["parts"]:
                if c["role"] == "user" and "text" in p:
                    users.append(p["text"])
                if "functionResponse" in p:
                    results.append(next(iter(p["functionResponse"]["response"].values())))
    return system, users, results


def _context(prompt: str) -> str:
    document = prompt.split("<document>\n", 1)[1].split("\n</document>", 1)[0]
    section = prompt.split("<section>\n", 1)[1].split("\n</section>", 1)[0]
    title = document.splitlines()[0]
    heading = section.split(". ", 1)[0]
    product = next((p.name for p in ex.customer().products if p.name in document), None)
    about = f" for the {product}" if product and product not in title else ""
    return f"This is the section '{heading}' of the document '{title}'{about}."


def _rerank(prompt: str) -> str:
    question = prompt.split("Question: ", 1)[1].split("\n", 1)[0]
    listing = prompt.split("\nPassages:\n", 1)[1].rsplit("\n\nWhich passages", 1)[0]
    passages = re.findall(r"^\[(\d+)\] (.*?)(?=^\[\d+\] |\Z)", listing, flags=re.M | re.S)
    k = int(re.search(r"Return the numbers of the (\d+)", prompt).group(1))
    q = np.array(synthetic_vector(question, 256, 1, 1.0))
    products = [p.name for p in ex.customer().products if p.name in question]
    scores = []
    for number, text in passages:
        s = float(q @ np.array(synthetic_vector(text, 256, 1, 1.0)))
        s += 0.5 * any(p in text for p in products)
        scores.append((s, int(number)))
    ranking = [n for _, n in sorted(scores, key=lambda x: -x[0])][:k]
    return json.dumps({"ranking": ranking})


@cache
def _questions() -> dict[str, object]:
    return {q.text: q for q in ex.answer_questions()}


SECTION_WORDS = {
    "Specifications": "specifications weight sound level",
    "Firmware": "firmware version",
}


def _answer(question, seen: str) -> str:
    gold = ex.customer().chunk(question.gold[-1])
    if gold.text in seen:
        return f"The documents state it in '{gold.doc_title} · {gold.heading}'.\nAnswer: {question.answer}"
    return "The search results do not contain this.\nAnswer: unknown"


def respond(provider: str, body: dict) -> list:
    system, users, results = _read(provider, body)
    last = users[-1]
    if last.startswith(CONTEXT_PROMPT.split("{", 1)[0]):
        return [Text(_context(last))]
    if last.startswith("Question: ") and "\nPassages:\n" in last:
        return [Text(_rerank(last))]
    if "tools" not in body:  # one search, then answer
        question = _questions()[last.rsplit("Question: ", 1)[1]]
        return [Text(_answer(question, last))]
    question = _questions()[users[0]]
    seen = "\n".join(results)
    gold = ex.customer().chunk(question.gold[-1])
    if "grep_documents" in json.dumps(body["tools"]):
        return _respond_grep(provider, question, results)
    if gold.text in seen or len(results) >= 3:
        return [Text(_answer(question, seen))]
    if not results:
        code = re.search(r"E-\d+", question.text)
        query = f"error code {code.group()}" if question.hops == 2 else question.text
    else:
        titles = re.findall(r"^\[(.+?) · Installation", seen, flags=re.M)
        first = ex.customer().chunk(question.gold[0])
        if question.hops == 2 and first.text in seen and titles:
            query = f"{titles[0]} {SECTION_WORDS[gold.heading]}"
        else:
            query = re.sub(r"[?.]", "", question.text)
    return [_tool_call(provider, len(results), query)]


def _respond_grep(provider: str, question, results: list[str]) -> list:
    seen = "\n".join(results)
    if ex.customer().chunk(question.gold[-1]).text in seen or len(results) >= 4:
        return [Text(_answer(question, seen))]
    words = sorted(re.findall(r"[A-Za-z]{5,}", question.text), key=len, reverse=True)
    code = re.search(r"E-\d+", question.text)
    tried = len(results)
    if results and results[-1].startswith("["):  # the last grep matched: read the first document
        doc = re.match(r"\[(.+?), line", results[-1]).group(1)
        return [_tool_call(provider, tried, doc, "read_document", "document_id")]
    pattern = code.group() if code and not results else words[min(tried, len(words) - 1)]
    return [_tool_call(provider, tried, pattern, "grep_documents", "pattern")]


def _tool_call(
    provider: str, n: int, query: str, name: str = "search_documents", arg: str = "query"
) -> ToolCall:
    call_id = f"{name}-{n}" if provider == "gemini" else f"call_{next(ids):04d}"
    if provider == "anthropic":
        call_id = f"toolu_{next(ids):04d}"
    return ToolCall(call_id, name, {arg: query})


class SyntheticChatServer:
    def __init__(self, provider: str):
        self.provider, self.model = provider, DEFAULT_MODELS[provider]

    def __call__(self, req: HttpRequest):
        blocks = respond(self.provider, req.body)
        prompt = approx_tokens(json.dumps(req.body, ensure_ascii=False))
        out = sum(
            approx_tokens(b.text if isinstance(b, Text) else json.dumps(b.arguments))
            for b in blocks
        )
        ttft, tps = LATENCY[self.provider]
        return getattr(self, f"_{self.provider}")(blocks, prompt, out), ttft + out / tps

    def _anthropic(self, blocks, prompt, out):
        content = [
            {"type": "text", "text": b.text}
            if isinstance(b, Text)
            else {"type": "tool_use", "id": b.id, "name": b.name, "input": b.arguments}
            for b in blocks
        ]
        stop = "tool_use" if any(isinstance(b, ToolCall) for b in blocks) else "end_turn"
        return {
            "id": f"msg_{next(ids):04d}",
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": {"input_tokens": prompt, "output_tokens": out},
        }

    def _openai(self, blocks, prompt, out):
        output = []
        for b in blocks:
            if isinstance(b, Text):
                output.append(
                    {
                        "type": "message",
                        "id": f"msg_{next(ids):04d}",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": b.text, "annotations": []}],
                    }
                )
            else:
                output.append(
                    {
                        "type": "function_call",
                        "id": f"fc_{next(ids):04d}",
                        "call_id": b.id,
                        "name": b.name,
                        "arguments": json.dumps(b.arguments),
                        "status": "completed",
                    }
                )
        return {
            "id": f"resp_{next(ids):04d}",
            "object": "response",
            "status": "completed",
            "model": f"{self.model}-2026-11-18",
            "output": output,
            "usage": {
                "input_tokens": prompt,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": out,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": prompt + out,
            },
        }

    def _gemini(self, blocks, prompt, out):
        parts = [
            {"text": b.text}
            if isinstance(b, Text)
            else {"functionCall": {"name": b.name, "args": b.arguments}}
            for b in blocks
        ]
        return {
            "candidates": [
                {"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}
            ],
            "usageMetadata": {
                "promptTokenCount": prompt,
                "candidatesTokenCount": out,
                "totalTokenCount": prompt + out,
            },
            "modelVersion": f"{self.model}-001",
        }


# --- generation --------------------------------------------------------------------------------


def _transport(server, cassette: str) -> RecordingTransport:
    return RecordingTransport(server, OUT / f"{cassette}.json", meta=META, digest=True)


def generate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ex.run_contexts(
        ex.llm_client(
            "anthropic",
            "",
            transport=_transport(SyntheticChatServer("anthropic"), "context-anthropic"),
        )
    )
    for provider in ex.EMBED_PROVIDERS:
        for texts in (*ex.VARIANTS, "queries"):
            cassette = f"embed-{texts}-{provider}"
            client = ex.embedder(
                provider, texts, transport=_transport(SyntheticEmbedServer(provider), cassette)
            )
            ex.run_embeddings(client, texts)
    ex.run_rerank(
        ex.llm_client(
            "anthropic",
            "",
            transport=_transport(SyntheticChatServer("anthropic"), "rerank-anthropic"),
        )
    )
    for provider in ex.PROVIDERS:
        for mode in ex.ANSWER_MODES:
            answers(provider, mode)
    print(f"{len(list(OUT.glob('*.json')))} synthetic cassettes in {OUT}")


def answers(provider: str, mode: str) -> None:
    cassette = f"answer-{mode}-{provider}"
    client = ex.llm_client(
        provider, "", transport=_transport(SyntheticChatServer(provider), cassette)
    )
    best = None
    if mode == "best":  # the tool's query embeddings, from the synthetic embedding server
        server = SyntheticEmbedServer("gemini")
        best = ex.best_tools(
            provider, transport=_transport(server, f"embed-best-{provider}-gemini")
        )
    ex.run_answers(client, mode, best)


def recorded_cassettes() -> list[str]:
    return sorted(
        p.name
        for p in OUT.glob("*.json")
        if json.loads(p.read_text("utf-8")).get("meta", {}).get("synthetic") is False
    )


def main(force: bool = False) -> None:
    real = recorded_cassettes()
    missing = [
        (p, m)
        for p in ex.PROVIDERS
        for m in ex.ANSWER_MODES
        if not (OUT / f"answer-{m}-{p}.json").exists()
    ]
    if real and not force and missing:  # a new scenario: write only its cassettes
        for provider, mode in missing:
            answers(provider, mode)
            print(f"synthetic: 03/answer-{mode}-{provider}.json")
        return
    if real and not force:
        sys.exit(
            f"{len(real)} cassettes in {OUT} hold recorded API responses ({', '.join(real[:3])}, ...)."
            " Overwriting them with synthetic data needs --force; to refresh them, record again."
        )
    generate()


if __name__ == "__main__":
    main("--force" in sys.argv)
