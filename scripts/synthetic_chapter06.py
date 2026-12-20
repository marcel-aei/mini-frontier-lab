"""Generates the synthetic cassettes and stores for chapter 06.

The synthetic agent is the rule-based agent of chapter 05 (``synthetic_chapter05.Agent``), with
an assumed slip probability per model: the small models slip as in chapter 05, the frontier
models a fifth as often. For the handover test one small model never slips in one workflow
(``GATE_SCALE``), so that the synthetic data also show what a Go looks like. On the pilot's new
cases it reads a history entry about another ticket of the same customer as one about this
ticket with an assumed probability, which the clarified rules of ``v2`` lower, and it treats a
reopened ticket as already escalated unless the rules say otherwise.

All of that is an assumption of this script, not a measurement: every file carries
``"synthetic": true``, and real responses replace them via the workflow *Record fixtures*
(chapter 06). Called from ``scripts/make_synthetic_fixtures.py``.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic_chapter04 import _call, _history  # noqa: E402
from synthetic_chapter05 import SLIP, Agent, SyntheticEvalServer, _rng  # noqa: E402

from lab.agent.examples import PROVIDERS  # noqa: E402
from lab.clients.base import Text  # noqa: E402
from lab.clients.recorder import RecordingTransport  # noqa: E402
from lab.handover import examples as ex  # noqa: E402

OUT = ex.FIXTURES
META = {
    "synthetic": True,
    "note": "Same format as the real API; content, tokens and latency are synthetic. "
    "Record real responses with the workflow 'Record fixtures', chapter 06.",
}
SCALE = {"small": {"anthropic": 0.7, "openai": 1.0, "gemini": 1.3}, "frontier": 0.15}
GATE_SCALE = {("openai", "visit"): 0.0}  # one workflow without slips: a synthetic Go
CONFUSE = {"signed": 0.4, "v2": 0.05}  # another ticket's history entry read as this ticket's


class Agent06(Agent):
    def __init__(self, provider, prompt, trial, defense, scale):
        super().__init__(provider, prompt, trial, defense)
        self.scale = scale

    def slip(self, ticket: str, kind: str, position: int) -> bool:
        p = SLIP[kind] * self.scale * (1 + 0.15 * position)
        return _rng(self.provider, self.prompt, self.trial, ticket, kind).random() < p


class Server06(SyntheticEvalServer):
    """Chapter 05's server with a slip scale per model and the rules version in force."""

    def __init__(self, provider: str, scale, version: str = "signed"):
        super().__init__(provider)
        self.scale, self.version = scale, version

    def _scale(self, user: str) -> float:
        if isinstance(self.scale, float):
            return self.scale
        kind = (
            "rma" if "send the unit back" in user else "visit" if "visit" in user else "escalation"
        )
        return GATE_SCALE.get((self.provider, kind), self.scale[self.provider])

    def _seen(self, result: str, user: str) -> str:
        """The ticket as the synthetic agent reads it."""
        if not result.startswith("{") or '"history"' not in result:
            return result
        info = json.loads(result)
        history = list(info["history"])
        if any("reopened" in h for h in history) and self.version == "v2":
            history = [h for h in history if not h.startswith("Escalated")]
        for i, h in enumerate(history):
            if "of the same customer" in h:
                confused = _rng("confuse", self.provider, user, self.trials[user]).random()
                if confused < CONFUSE[self.version]:
                    history[i] = re.sub(
                        r" for ticket T-\d+ of the same customer", " for this ticket", h
                    )
                    history[i] = re.sub(
                        r"Ticket T-\d+ of the same customer was escalated", "Escalated", history[i]
                    )
                else:
                    history[i] = ""
        info["history"] = [h for h in history if h]
        return json.dumps(info)

    def respond(self, body: dict) -> list:
        system, user, calls, results = _history(self.provider, body)
        if not calls:
            self.trials[user] += 1
        agent = Agent06(self.provider, user, self.trials[user], "other", self._scale(user))
        plan = agent.plan()
        try:
            call = plan.send(None)
            for result in results:
                call = plan.send(self._seen(result, user))
        except StopIteration:
            return [Text(" ".join(f"{t}: handled as the workflow demands." for t in agent.tickets))]
        return [_call(self.provider, len(calls), *call)]


def _suite() -> None:
    for provider, model, size in ex.MODELS:
        server = Server06(provider, SCALE[size][provider] if size == "small" else SCALE[size])
        transport = RecordingTransport(server, OUT / f"suite-{model}.json", meta=META, digest=True)
        ex.run_suite(ex.suite_client(provider, model, transport=transport))
        print(f"suite-{model}")


def _gateway() -> None:
    """The suite of the small models through the gateway (lesson 06.11): the same synthetic agent,
    which reads the placeholders as it would read the values."""
    from lab.gateway import examples as gx

    for provider, model in gx.SMALL.items():
        server = Server06(provider, SCALE["small"][provider])
        path = OUT / f"gateway-suite-{model}.json"
        transport = RecordingTransport(server, path, meta=META, digest=True)
        gateway, _ = gx.gateway_client(provider, model, transport=transport)
        gx.run_gateway_suite(gateway)
        print(f"gateway-suite-{model}")


def generate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    _suite()
    _gateway()
    for p in PROVIDERS:
        ex.record_gate(p, Server06(p, SCALE["small"]), "", META)
        ex.record_pilot(p, Server06(p, SCALE["small"]), "", META)
        for version in ex.FLYWHEEL_VERSIONS:
            ex.record_flywheel(p, version, Server06(p, SCALE["small"], version), "", META)
        print(f"stores of {p}")
    print(f"{len(list(OUT.glob('*.json')))} synthetic files in {OUT}")


def recorded_cassettes() -> list[str]:
    return sorted(
        p.name
        for p in OUT.glob("*.json")
        if json.loads(p.read_text("utf-8")).get("meta", {}).get("synthetic") is False
    )


def main(force: bool = False) -> None:
    real = recorded_cassettes()
    if real and not force and not any(n.startswith("gateway-") for n in real):
        print(
            f"{len(real)} files in {OUT} hold recorded API responses; only the gateway's are new."
        )
        _gateway()
        return
    if real and not force:
        sys.exit(
            f"{len(real)} files in {OUT} hold recorded API responses ({', '.join(real[:3])}, ...)."
            " Overwriting them with synthetic data needs --force; to refresh them, record again."
        )
    generate()


if __name__ == "__main__":
    main("--force" in sys.argv)
