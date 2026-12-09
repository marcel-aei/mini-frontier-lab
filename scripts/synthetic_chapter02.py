"""Generates the synthetic cassettes for chapter 02.

A synthetic server answers in each provider's JSON and SSE format. It reads the request like an
ideal model would: questions are answered by the oracle of ``lab.chat.conversations`` from
whatever text is in the prompt, summaries and memories keep every fact they see. Token counts are
estimated, cached tokens follow prefix caching (none for Gemini, as recorded in chapter 01), and
latencies are generated. Every cassette carries ``"synthetic": true``.

Real responses replace these files via ``make record CHAPTER=02`` or the workflow
*Record fixtures*. Called from ``scripts/make_synthetic_fixtures.py``.
"""

from __future__ import annotations

import itertools
import json
import re
import sys

from lab.chat import examples as ex
from lab.chat.context import COMPACT_SYSTEM, STRATEGIES
from lab.chat.conversations import QUESTION_INTRO, fact_sentence, oracle_answer, oracle_facts
from lab.chat.layout import shared_prefix
from lab.chat.memory import MEMORY_SYSTEM
from lab.clients.base import HttpRequest
from lab.clients.fake import approx_tokens
from lab.clients.recorder import RecordingTransport
from lab.core.config import FIXTURES_DIR
from lab.core.cost import DEFAULT_MODELS

OUT = FIXTURES_DIR / "02"
LATENCY = {"anthropic": (0.45, 180.0), "openai": (0.35, 220.0), "gemini": (0.30, 250.0)}
META = {
    "synthetic": True,
    "note": "Same format as the real API; content, tokens and latency are synthetic. "
    "Record real responses with 'make record CHAPTER=02'.",
}

TREE_ANSWERS = {
    ex.TREE_PROMPTS["name"]: ["Tokenwerk Lab"],
    ex.TREE_PROMPTS["mission"]: [
        "Tokenwerk Lab measures what language models really do, one experiment at a time."
    ],
    ex.TREE_PROMPTS["mission-edit"]: [
        "Clear skies for understanding today, with a steady front of experiments moving in.",
        "Forecast: scattered insights, rising evidence and a high chance of reproducible results.",
    ],
}

STREAM_TEXT = (
    "The provider does not send the answer in one piece. With streaming switched on, the server "
    "keeps the HTTP connection open and writes server-sent events, one small JSON object per "
    "event, each with a few new tokens. The chat backend reads these events as they arrive, "
    "translates them into its own format and forwards them to the browser, usually again as "
    "server-sent events or over a websocket. The browser appends every delta to the message on "
    "the screen, so the user sees the first words after a fraction of a second instead of "
    "waiting for the whole answer. At the same time the backend writes the deltas into a log, "
    "so a client that reconnects can continue from the last event it saw. When the user presses "
    "stop, the backend closes the connection to the provider and stores the partial answer. "
    "The last event carries the usage: the number of input and output tokens, which the "
    "backend needs for the bill. A cancelled stream never receives that event, so the backend "
    "has to estimate the tokens it was charged for."
)


def _system_text(provider: str, body: dict) -> str:
    if provider == "anthropic":
        s = body.get("system", "")
        return s if isinstance(s, str) else "".join(b["text"] for b in s)
    if provider == "openai":
        return body.get("instructions", "")
    return "".join(p["text"] for p in body.get("systemInstruction", {}).get("parts", []))


def _message_texts(provider: str, body: dict) -> list[str]:
    if provider == "anthropic":
        return [
            "".join(b.get("text", "") for b in m["content"] if b.get("type") == "text")
            for m in body["messages"]
        ]
    if provider == "openai":
        return [i.get("content", "") for i in body["input"] if "content" in i]
    return ["".join(p.get("text", "") for p in c["parts"]) for c in body["contents"]]


def _answer(system: str, messages: list[str], counters: dict) -> str:
    last = messages[-1]
    everything = system + "\n" + "\n".join(messages)
    if system.startswith(COMPACT_SYSTEM[:40]):
        facts = oracle_facts(last)
        return " ".join(fact_sentence(k, v) for k, v in facts.items()) or "No facts so far."
    if system.startswith(MEMORY_SYSTEM[:40]):
        facts = oracle_facts(last)
        return json.dumps({"memories": [{"key": k, "value": v} for k, v in facts.items()]})
    if QUESTION_INTRO in last:
        return oracle_answer(everything, last)
    if last in TREE_ANSWERS:
        options = TREE_ANSWERS[last]
        i = counters.setdefault(last, itertools.count())
        return options[next(i) % len(options)]
    if last.startswith(ex.STREAM_PROMPT[:30]):
        return STREAM_TEXT
    question = re.sub(r"\s*\[Current time:.*\]$", "", last, flags=re.S)
    words = set(re.findall(r"[a-z]+", question.lower()))
    title, text = max(
        ex._POLICIES, key=lambda p: len(words & set(re.findall(r"[a-z]+", p[1].lower())))
    )
    return f"According to the handbook section on {title.lower()}: {text.split('. ')[0]}."


class SyntheticChatServer:
    def __init__(self, provider: str):
        self.provider = provider
        self.model = DEFAULT_MODELS[provider]
        self.seen: list[str] = []
        self.ids = itertools.count(1)
        self.counters: dict = {}

    def _usage(self, body: dict, out_text: str) -> tuple[int, int, int, int]:
        system, messages = _system_text(self.provider, body), _message_texts(self.provider, body)
        linear = system + "\n" + "\n".join(messages)
        prompt = approx_tokens(json.dumps(body, ensure_ascii=False))
        best = max((shared_prefix(linear, s) for s in self.seen), default=0)
        self.seen.append(linear)
        cached = approx_tokens(linear[:best]) if best else 0
        cached = min(prompt, (cached // 128) * 128) if cached >= 1024 else 0
        if self.provider == "gemini":
            cached = 0
        return prompt, cached, approx_tokens(out_text), len(messages)

    def _respond(self, req: HttpRequest) -> tuple[str, tuple[int, int, int, int]]:
        system = _system_text(self.provider, req.body)
        messages = _message_texts(self.provider, req.body)
        text = _answer(system, messages, self.counters)
        return text, self._usage(req.body, text)

    def __call__(self, req: HttpRequest):
        text, (prompt, cached, out, _) = self._respond(req)
        ttft, tps = LATENCY[self.provider]
        return self._json(text, prompt, cached, out), ttft + prompt / 40_000 + out / tps

    def stream(self, req: HttpRequest):
        text, (prompt, cached, out, _) = self._respond(req)
        ttft, tps = LATENCY[self.provider]
        ttft += prompt / 40_000
        words = re.findall(r"\S+\s*", text)
        chunks = ["".join(words[i : i + 3]) for i in range(0, len(words), 3)]
        times = [
            round(ttft + sum(approx_tokens(c) for c in chunks[:i]) / tps, 4)
            for i in range(len(chunks))
        ]
        end = round(ttft + out / tps, 4)
        yield from getattr(self, f"_sse_{self.provider}")(chunks, times, end, prompt, cached, out)

    # --- JSON responses ----------------------------------------------------------------------

    def _json(self, text: str, prompt: int, cached: int, out: int) -> dict:
        return getattr(self, f"_{self.provider}")(text, prompt, cached, out)

    def _anthropic(self, text, prompt, cached, out):
        return {
            "id": f"msg_{next(self.ids):04d}",
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": self._anthropic_usage(prompt, cached, out),
        }

    @staticmethod
    def _anthropic_usage(prompt, cached, out):
        return {
            "input_tokens": 3,
            "cache_creation_input_tokens": max(0, prompt - cached - 3),
            "cache_read_input_tokens": cached,
            "output_tokens": out,
        }

    def _openai(self, text, prompt, cached, out):
        return {
            "id": f"resp_{next(self.ids):04d}",
            "object": "response",
            "status": "completed",
            "model": f"{self.model}-2026-11-18",
            "output": [
                {
                    "type": "message",
                    "id": f"msg_{next(self.ids):04d}",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": prompt,
                "input_tokens_details": {"cached_tokens": cached},
                "output_tokens": out,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": prompt + out,
            },
        }

    def _gemini(self, text, prompt, cached, out):
        return {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": "STOP",
                    "index": 0,
                }
            ],
            "usageMetadata": {
                "promptTokenCount": prompt,
                "candidatesTokenCount": out,
                "totalTokenCount": prompt + out,
            },
            "modelVersion": f"{self.model}-001",
        }

    # --- SSE streams -------------------------------------------------------------------------

    def _sse_anthropic(self, chunks, times, end, prompt, cached, out):
        usage = self._anthropic_usage(prompt, cached, 1)
        start = {
            "type": "message_start",
            "message": {
                "id": f"msg_{next(self.ids):04d}",
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": None,
                "usage": usage,
            },
        }
        yield times[0], json.dumps(start)
        yield (
            times[0],
            json.dumps(
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                }
            ),
        )
        for t, c in zip(times, chunks, strict=True):
            delta = {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": c},
            }
            yield t, json.dumps(delta)
        yield end, json.dumps({"type": "content_block_stop", "index": 0})
        yield (
            end,
            json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": out},
                }
            ),
        )
        yield end, json.dumps({"type": "message_stop"})

    def _sse_openai(self, chunks, times, end, prompt, cached, out):
        yield times[0], json.dumps({"type": "response.created", "sequence_number": 0})
        for i, (t, c) in enumerate(zip(times, chunks, strict=True), 1):
            yield (
                t,
                json.dumps(
                    {"type": "response.output_text.delta", "sequence_number": i, "delta": c}
                ),
            )
        full = self._openai("".join(chunks), prompt, cached, out)
        yield end, json.dumps({"type": "response.completed", "response": full})

    def _sse_gemini(self, chunks, times, end, prompt, cached, out):
        for i, (t, c) in enumerate(zip(times, chunks, strict=True)):
            chunk = {
                "candidates": [{"content": {"role": "model", "parts": [{"text": c}]}, "index": 0}],
                "modelVersion": f"{self.model}-001",
            }
            if i == len(chunks) - 1:
                chunk["candidates"][0]["finishReason"] = "STOP"
                chunk["usageMetadata"] = {
                    "promptTokenCount": prompt,
                    "candidatesTokenCount": out,
                    "totalTokenCount": prompt + out,
                }
            yield (t if i < len(chunks) - 1 else end), json.dumps(chunk)


def _client(provider: str, cassette: str):
    server = SyntheticChatServer(provider)
    transport = RecordingTransport(
        server, OUT / f"{cassette}.json", meta=META, digest=True, inner_stream=server.stream
    )
    return ex.chat_client(provider, cassette, transport=transport)


def generate(providers=ex.PROVIDERS) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if "anthropic" in providers:
        ex.run_tree(_client("anthropic", "tree-anthropic"))
    for p in providers:
        for position in ("tail", "head"):
            ex.run_layout(_client(p, f"layout-{position}-{p}"), position)
        ex.run_rot(_client(p, f"rot-{p}"))
        for strategy in STRATEGIES:
            ex.run_recall(_client(p, f"recall-{strategy}-{p}"), strategy)
        ex.run_stream(_client(p, f"stream-{p}"))
    print(f"{len(list(OUT.glob('*.json')))} synthetic cassettes in {OUT}")


def recorded_cassettes() -> list[str]:
    return sorted(
        p.name
        for p in OUT.glob("*.json")
        if json.loads(p.read_text("utf-8")).get("meta", {}).get("synthetic") is False
    )


def main(force: bool = False) -> None:
    real = recorded_cassettes()
    if real and not force:
        sys.exit(
            f"{len(real)} cassettes in {OUT} hold recorded API responses ({', '.join(real[:3])}, ...)."
            " Overwriting them with synthetic data needs --force; to refresh them, record again."
        )
    generate()


if __name__ == "__main__":
    main("--force" in sys.argv)
