"""Erzeugt die synthetischen Kassetten für Kapitel 01.

Synthetisch heißt: die Antworten haben exakt das JSON-Format der echten APIs, Inhalt, Tokenzahlen
und Latenzen sind aber hier erzeugt, nicht gemessen. Jede Kassette trägt ``meta.synthetic``.
Echte Aufnahmen macht ``make record`` (braucht API-Keys) und überschreibt diese Dateien.

Dazu entsteht ``data/fixtures/01/billing.csv``: die Abrechnung, so wie der Anbieter sie aus
seinen *eigenen* Usage-Feldern berechnen würde. Sie ist die Ground Truth der Boss-Quest.

Aufruf: ``uv run python scripts/make_synthetic_fixtures.py``
"""

from __future__ import annotations

import csv
import itertools
import json
import os

os.environ["EXTERNAL_MODE"] = (
    "record"  # nur damit make_client nicht abspielt; Transport ersetzen wir
)

from lab.clients import Message, Text, Thinking, ToolCall, run_tool_loop  # noqa: E402
from lab.clients.base import HttpRequest  # noqa: E402
from lab.clients.examples import LAB_HANDBUCH, PROMPTS, PROVIDERS, TOOLS  # noqa: E402
from lab.clients.fake import approx_tokens  # noqa: E402
from lab.clients.recorder import RecordingTransport  # noqa: E402
from lab.core.config import FIXTURES_DIR  # noqa: E402
from lab.core.cost import DEFAULT_MODELS  # noqa: E402

OUT = FIXTURES_DIR / "01"

# Synthetische Latenzparameter: Zeit bis zum ersten Token (s) und Tokens pro Sekunde.
LATENCY = {"anthropic": (0.45, 180.0), "openai": (0.35, 220.0), "gemini": (0.30, 250.0)}

# Preisblatt der "Rechnung". Bewusst getrennt von lab.core.cost: die Quest prüft, ob unser
# Kostenmodell dieselbe Zahl ergibt wie die Abrechnung des Anbieters.
INVOICE = {
    "claude-haiku-5-5": {"in": 0.10, "out": 0.50, "cache_read": 0.01, "cache_write_factor": 1.25},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "cache_read": 0.10, "cache_write_factor": 1.25},
    "claude-opus-5-5": {"in": 4.00, "out": 20.00, "cache_read": 0.20, "cache_write_factor": 1.25},
    "gpt-6-luna": {"in": 0.10, "out": 0.50, "cache_read": 0.01},
    "gemini-3.5-flash-lite": {"in": 0.30, "out": 2.50, "cache_read": 0.03},
}

ids = itertools.count(1)


def _id(prefix: str) -> str:
    return f"{prefix}_{next(ids):04d}"


class SyntheticServer:
    """Antwortet im Format eines Anbieters mit einer festen Folge von Zügen."""

    def __init__(self, provider: str, model: str, turns: list[list], reasoning: list[int]):
        self.provider, self.model, self.turns, self.reasoning = provider, model, turns, reasoning
        self.step = 0
        self.prev_prompt = 0

    def __call__(self, req: HttpRequest):
        blocks = self.turns[self.step]
        reasoning = self.reasoning[self.step]
        self.step += 1
        self.has_system = bool(req.body.get("system"))
        prompt = approx_tokens(json.dumps(req.body, ensure_ascii=False))
        visible = sum(approx_tokens(json.dumps(_plain(b), ensure_ascii=False)) for b in blocks)
        out = visible + reasoning
        ttft, tps = LATENCY[self.provider]
        latency = ttft + prompt / 40_000 + out / tps
        builder = getattr(self, f"_{self.provider}")
        data = builder(blocks, prompt, out, reasoning)
        self.prev_prompt = prompt
        return data, latency

    def _implicit_cached(self, prompt: int) -> int:
        shared = min(prompt, self.prev_prompt)
        return (shared // 128) * 128 if shared >= 1024 else 0

    def _anthropic(self, blocks, prompt, out, reasoning):
        content = []
        for b in blocks:
            if isinstance(b, Thinking):
                content.append({"type": "thinking", "thinking": "", "signature": _id("sig")})
            elif isinstance(b, Text):
                content.append({"type": "text", "text": b.text})
            elif isinstance(b, ToolCall):
                content.append(
                    {"type": "tool_use", "id": b.id, "name": b.name, "input": b.arguments}
                )
        system_tokens = approx_tokens(LAB_HANDBUCH) if self.has_system else 0
        first = self.step == 1
        usage = {
            "input_tokens": prompt - system_tokens,
            "cache_creation_input_tokens": system_tokens if first else 0,
            "cache_read_input_tokens": 0 if first else system_tokens,
            "output_tokens": out,
        }
        stop = "tool_use" if any(isinstance(b, ToolCall) for b in blocks) else "end_turn"
        return {
            "id": _id("msg"),
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": content,
            "stop_reason": stop,
            "stop_sequence": None,
            "usage": usage,
        }

    def _openai(self, blocks, prompt, out, reasoning):
        output = []
        if reasoning:
            output.append({"type": "reasoning", "id": _id("rs"), "summary": []})
        for b in blocks:
            if isinstance(b, Text):
                output.append(
                    {
                        "type": "message",
                        "id": _id("msg"),
                        "role": "assistant",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": b.text, "annotations": []}],
                    }
                )
            elif isinstance(b, ToolCall):
                output.append(
                    {
                        "type": "function_call",
                        "id": _id("fc"),
                        "call_id": b.id,
                        "name": b.name,
                        "arguments": json.dumps(b.arguments, ensure_ascii=False),
                        "status": "completed",
                    }
                )
        cached = self._implicit_cached(prompt)
        return {
            "id": _id("resp"),
            "object": "response",
            "status": "completed",
            "model": f"{self.model}-2026-11-18",
            "output": output,
            "usage": {
                "input_tokens": prompt,
                "input_tokens_details": {"cached_tokens": cached},
                "output_tokens": out,
                "output_tokens_details": {"reasoning_tokens": reasoning},
                "total_tokens": prompt + out,
            },
        }

    def _gemini(self, blocks, prompt, out, reasoning):
        parts = []
        for b in blocks:
            if isinstance(b, Text):
                parts.append({"text": b.text})
            elif isinstance(b, ToolCall):
                parts.append({"functionCall": {"name": b.name, "args": b.arguments}})
        cached = self._implicit_cached(prompt)
        usage = {
            "promptTokenCount": prompt,
            "candidatesTokenCount": out - reasoning,
            "thoughtsTokenCount": reasoning,
            "totalTokenCount": prompt + out,
        }
        if cached:
            usage["cachedContentTokenCount"] = cached
        return {
            "candidates": [
                {"content": {"role": "model", "parts": parts}, "finishReason": "STOP", "index": 0}
            ],
            "usageMetadata": usage,
            "modelVersion": f"{self.model}-001",
        }


def _plain(b):
    if isinstance(b, Text):
        return b.text
    if isinstance(b, ToolCall):
        return {"name": b.name, "arguments": b.arguments}
    return ""


def _call(provider: str, name: str, args: dict, n: int) -> ToolCall:
    # Gemini vergibt keine IDs, unser Adapter erzeugt sie als name-index.
    call_id = (
        f"{name}-{n}"
        if provider == "gemini"
        else _id("toolu" if provider == "anthropic" else "call")
    )
    return ToolCall(call_id, name, args)


def scenario_turns(provider: str, scenario: str) -> tuple[list[list], list[int], str]:
    think = [Thinking("")] if provider == "anthropic" else []
    if scenario == "hallo":
        text = (
            "Ein Token ist ein Stück Text, meist ein Wortteil von etwa vier Zeichen, "
            "in das ein Sprachmodell seine Ein- und Ausgabe zerlegt."
        )
        return [[*think, Text(text)]], [48], PROMPTS["hallo"]
    if scenario == "tool-loop":
        t1 = [
            *think,
            _call(provider, "wetter", {"stadt": "Berlin"}, 0),
            _call(provider, "wetter", {"stadt": "München"}, 1),
        ]
        t2 = [*think, _call(provider, "rechner", {"ausdruck": "21 - 17"}, 0)]
        t3 = [
            Text(
                "In Berlin sind es 17 °C bei bewölktem Himmel, in München 21 °C und sonnig. "
                "München ist damit 4 °C wärmer."
            )
        ]
        return [t1, t2, t3], [96, 40, 24], PROMPTS["tool-loop"]
    if scenario == "tool-error":
        t1 = [*think, _call(provider, "rechner", {"ausdruck": "7 / 0"}, 0)]
        t2 = [
            Text(
                "Der Rechner meldet eine Division durch null: 7 geteilt durch 0 ist nicht "
                "definiert."
            )
        ]
        return [t1, t2], [64, 32], PROMPTS["tool-error"]
    raise ValueError(scenario)


def effort_turns(effort: str):
    reasoning = {"low": 180, "medium": 1450, "high": 5200}[effort]
    text = "Unter 100 gibt es 25 Primzahlen."
    return [[Thinking(""), Text(text)]], [reasoning]


def record(provider: str, cassette: str, turns, reasoning, run, **client_kw) -> None:
    from lab.clients import CLIENTS

    model = DEFAULT_MODELS[provider]
    server = SyntheticServer(provider, model, turns, reasoning)
    meta = {
        "synthetic": True,
        "note": "Format wie die echte API, Inhalt, Tokens und Latenz synthetisch. "
        "Mit 'make record' echt aufnehmen.",
    }
    transport = RecordingTransport(server, OUT / cassette, meta=meta)
    client = CLIENTS[provider](model, transport, **client_kw)
    run(client)


def billing_rows() -> list[dict]:
    rows = []
    for path in sorted(OUT.glob("*.json")):
        data = json.loads(path.read_text("utf-8"))
        for i, it in enumerate(data["interactions"]):
            resp, url = it["response"], it["url"]
            if "anthropic" in url:
                model = it["request"]["model"]
                p, u = INVOICE[model], resp["usage"]
                usd = (
                    u["input_tokens"] * p["in"]
                    + u["cache_creation_input_tokens"] * p["in"] * p["cache_write_factor"]
                    + u["cache_read_input_tokens"] * p["cache_read"]
                    + u["output_tokens"] * p["out"]
                ) / 1e6
            elif "openai" in url:
                model = it["request"]["model"]
                p, u = INVOICE[model], resp["usage"]
                cached = u["input_tokens_details"]["cached_tokens"]
                usd = (
                    (u["input_tokens"] - cached) * p["in"]
                    + cached * p["cache_read"]
                    + u["output_tokens"] * p["out"]
                ) / 1e6
            else:
                model = url.rsplit("/", 1)[1].split(":")[0]
                p, u = INVOICE[model], resp["usageMetadata"]
                cached = u.get("cachedContentTokenCount", 0)
                usd = (
                    (u["promptTokenCount"] - cached) * p["in"]
                    + cached * p["cache_read"]
                    + (u["candidatesTokenCount"] + u.get("thoughtsTokenCount", 0)) * p["out"]
                ) / 1e6
            rows.append(
                {"cassette": f"01/{path.name}", "request": i, "model": model, "usd": f"{usd:.9f}"}
            )
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for provider in PROVIDERS:
        kw = {"cache_system": True} if provider == "anthropic" else {}
        for scenario in ("hallo", "tool-loop", "tool-error"):
            turns, reasoning, prompt = scenario_turns(provider, scenario)

            def run(client, prompt=prompt, scenario=scenario):
                msgs = [Message.user(prompt)]
                if scenario == "hallo":
                    client.complete(msgs, system=LAB_HANDBUCH)
                else:
                    run_tool_loop(client, msgs, TOOLS, system=LAB_HANDBUCH)

            record(provider, f"{scenario}-{provider}.json", turns, reasoning, run, **kw)
    for effort in ("low", "medium", "high"):
        turns, reasoning = effort_turns(effort)

        def run(client):
            client.complete([Message.user("Wie viele Primzahlen gibt es unter 100?")])

        record("anthropic", f"effort-{effort}-anthropic.json", turns, reasoning, run, effort=effort)

    rows = billing_rows()
    with (OUT / "billing.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["cassette", "request", "model", "usd"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(list(OUT.glob('*.json')))} Kassetten, {len(rows)} Abrechnungszeilen in {OUT}")


if __name__ == "__main__":
    main()
