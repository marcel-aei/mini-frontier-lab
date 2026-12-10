"""A guard for long recordings: stop early instead of paying for a broken run.

A recording of thousands of episodes fails in a few typical ways, each of which is cheap to see
early and expensive to see at the end:

* the bill grows past what was planned (a loop, a long context, a wrong price);
* answers are cut off at ``max_tokens``, so the agent's moves are not what the model meant;
* a provider keeps refusing requests, or a request format is wrong (HTTP 400), so every
  further request is wasted;
* the code that runs the episodes raises.

``Guard`` wraps the transport of every client of a recording. It prices each response with
``lab.core.cost``, counts stop reasons and errors per model, and trips when a limit is crossed.
Once tripped, every further request raises ``GuardTripped`` at once, in every thread, so a
recording with many workers ends within seconds and keeps what it has written so far.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from lab.clients.base import HttpRequest, Transport
from lab.core.cost import cost_usd


class GuardTripped(RuntimeError):
    """A limit of the recording was crossed; nothing more is sent."""


@dataclass
class ModelStats:
    responses: int = 0
    errors: int = 0
    cost_usd: float = 0.0
    stops: Counter = field(default_factory=Counter)

    def share(self, stop: str) -> float:
        return self.stops[stop] / self.responses if self.responses else 0.0


@dataclass
class Guard:
    """Limits shared by all clients of one recording.

    * ``budget_usd``: stop when the priced responses cost more.
    * ``max_truncated``: stop when more than this share of a model's responses ended at
      ``max_tokens``, once ``min_responses`` responses are in; ``max_other`` the same for
      responses that ended for another reason (a refusal, a content filter).
    * ``max_errors``: stop when a model's requests failed this many times after the transport's
      own retries. A client error (HTTP 400 to 404) stops at once: repeating it cannot help.
    """

    budget_usd: float
    max_truncated: float = 0.02
    max_other: float = 0.05
    min_responses: int = 50
    max_errors: int = 3
    pause_s: float = 60.0
    stats: dict[str, ModelStats] = field(default_factory=dict)
    reason: str = ""
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def spent_usd(self) -> float:
        return sum(s.cost_usd for s in self.stats.values())

    def trip(self, reason: str) -> None:
        with self._lock:
            if not self.reason:
                self.reason = reason

    def check(self) -> None:
        if self.reason:
            raise GuardTripped(self.reason)

    def wrap(self, inner: Transport, provider: str, model: str) -> Transport:
        """The transport ``inner``, priced and checked for ``model``."""
        from lab.clients import CLIENTS

        parse = CLIENTS[provider](model, inner).parse_response
        return GuardedTransport(self, inner, model, parse)

    def observe(self, model: str, response: Any) -> None:
        cost = cost_usd(response.usage, model)
        with self._lock:
            s = self.stats.setdefault(model, ModelStats())
            s.responses += 1
            s.cost_usd += cost
            s.stops[response.stop_reason] += 1
            truncated = s.share("max_tokens")
            other = s.share("other") + s.share("refusal")
            enough = s.responses >= self.min_responses
            spent = self.spent_usd
        if spent > self.budget_usd:
            self.trip(f"budget of {self.budget_usd:.2f} USD reached ({spent:.2f} USD spent)")
        elif enough and truncated > self.max_truncated:
            self.trip(f"{model}: {truncated:.1%} of responses cut off at max_tokens")
        elif enough and other > self.max_other:
            self.trip(
                f"{model}: {other:.1%} of responses ended for another reason (refusal, filter)"
            )

    def error(self, model: str, exc: Exception) -> None:
        with self._lock:
            s = self.stats.setdefault(model, ModelStats())
            s.errors += 1
            errors = s.errors
        text = str(exc)
        if any(f"HTTP {code}" in text for code in (400, 401, 403, 404)):
            self.trip(f"{model}: {text[:300]}")
        elif errors >= self.max_errors:
            self.trip(f"{model}: {errors} requests failed after retries, last: {text[:300]}")

    def summary(self) -> str:
        lines = [f"spent {self.spent_usd:.2f} of {self.budget_usd:.2f} USD"]
        for model, s in sorted(self.stats.items()):
            stops = ", ".join(f"{k} {v}" for k, v in s.stops.most_common())
            lines.append(
                f"{model:<24} {s.responses:>6} responses  {s.cost_usd:>8.3f} USD  "
                f"errors {s.errors}  stops: {stops}"
            )
        if self.reason:
            lines.append(f"STOPPED: {self.reason}")
        return "\n".join(lines)


@dataclass
class GuardedTransport:
    guard: Guard
    inner: Transport
    model: str
    parse: Callable[[dict[str, Any], float], Any]

    def __call__(self, req: HttpRequest) -> tuple[dict[str, Any], float]:
        g = self.guard
        g.check()
        for attempt in range(2):  # the inner transport retries; one more round after a pause
            try:
                data, latency = self.inner(req)
                break
            except Exception as exc:  # noqa: BLE001 - every failure is counted
                g.error(self.model, exc)
                g.check()
                if attempt == 1:
                    raise
                time.sleep(g.pause_s)
        g.observe(self.model, self.parse(data, latency))  # paid for: recorded even if it trips
        return data, latency


def guarded(job: Callable[..., Any], guard: Guard) -> Callable[..., Any]:
    """``job`` that trips ``guard`` when it raises, so the other workers stop too."""

    def run(*args, **kwargs):
        try:
            return job(*args, **kwargs)
        except GuardTripped:
            raise
        except Exception as exc:
            guard.trip(f"{getattr(job, '__name__', 'job')} raised {type(exc).__name__}: {exc}")
            raise

    return run
