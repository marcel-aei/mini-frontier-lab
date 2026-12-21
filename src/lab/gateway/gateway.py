"""The gateway: one place between the customer's applications and the model providers.

``Gateway`` wraps a client and has the same interface (``complete``), so an agent loop, the
environment of chapter 05 or the chat app of chapter 02 runs through it unchanged. On every call:

1. **Quota.** The tenant's token bucket and monthly budget; a request above either is refused with
   ``QuotaExceeded`` before it costs anything.
2. **Pseudonymization.** Every message goes out with personal data replaced by tokens: tool results
   field by field, text by the detector, values the vault already holds wherever they appear. The
   system prompt gets a note on placeholders (``pii.NOTE``).
3. **Request checks.** Size, credentials, and any value of the vault still in the request
   (``guard.request_checks``): a finding stops the request.
4. **Restoration.** Tokens in the answer's text and tool arguments are replaced by their values, so
   the tools and the person reading the reply see real data. Tokens the vault did not issue are
   counted; they stay as they are.
5. **Audit.** One entry per request: tenant, model, tokens, cost, replacements, findings.

The conversation the caller keeps holds real values. When it comes back on the next turn, the
gateway sends the provider the exact blocks it received from it (``_sent``): a signed thinking
block or a tool call with a provider signature must return unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from lab.clients.base import (
    LLMClient,
    Message,
    Response,
    Text,
    Thinking,
    Tool,
    ToolCall,
    ToolResult,
)
from lab.gateway.audit import AuditLog
from lab.gateway.guard import request_checks
from lab.gateway.pii import NOTE, Detector, Pseudonymizer, Vault, restore
from lab.gateway.quota import Tenant, TokenBucket

ENV_FIELDS = {"customer": "NAME", "customer_email": "EMAIL", "serial": "SERIAL"}


class QuotaExceeded(RuntimeError):
    """The tenant's quota or budget refuses the request (HTTP 429 at a real gateway)."""


class RequestRefused(RuntimeError):
    """A request check found something that must not go out."""


@dataclass
class Gateway:
    inner: LLMClient
    tenant: Tenant
    vault: Vault
    audit: AuditLog = field(default_factory=AuditLog)
    detector: Detector = field(default_factory=Detector)
    clock: Any = None  # a callable that returns seconds; None: no rate limit
    spent_usd: float = 0.0
    unknown_tokens: int = 0  # tokens in answers that the vault did not issue
    _bucket: TokenBucket | None = None
    _sent: dict[tuple[str, str], Any] = field(default_factory=dict)
    _masked: dict[str, str] = field(default_factory=dict)  # tool results already masked

    def __post_init__(self) -> None:
        if self.tenant.tokens_per_minute:
            rate = self.tenant.tokens_per_minute / 60
            self._bucket = TokenBucket(rate, self.tenant.tokens_per_minute)

    @property
    def provider(self) -> str:
        return self.inner.provider

    @property
    def model(self) -> str:
        return self.inner.model

    # --- outgoing ------------------------------------------------------------------------

    def _mask_block(self, block, p: Pseudonymizer):
        if isinstance(block, Text):
            if ("text", block.text) not in self._sent:
                self._sent[("text", block.text)] = Text(p.text(block.text))
            return self._sent[("text", block.text)]
        if isinstance(block, ToolCall):
            if ("call", block.id) in self._sent:
                return self._sent[("call", block.id)]
            return replace(block, arguments=p.value(block.arguments))
        if isinstance(block, ToolResult):
            if block.content not in self._masked:  # each result is masked once, then reused
                self._masked[block.content] = p.json_or_text(block.content)
            return replace(block, content=self._masked[block.content])
        return block  # thinking goes back exactly as the provider sent it

    def mask(self, messages: Sequence[Message], p: Pseudonymizer) -> list[Message]:
        return [Message(m.role, tuple(self._mask_block(b, p) for b in m.content)) for m in messages]

    # --- incoming ------------------------------------------------------------------------

    def _restore_block(self, block):
        if isinstance(block, Text):
            self.unknown_tokens += len(self.vault.unknown(block.text))
            out = Text(self.vault.restore(block.text))
            self._sent[("text", out.text)] = block
            return out
        if isinstance(block, ToolCall):
            self.unknown_tokens += len(self.vault.unknown(json.dumps(block.arguments)))
            self._sent[("call", block.id)] = block
            return replace(block, arguments=restore(block.arguments, self.vault))
        if isinstance(block, Thinking):
            return block
        return block

    # --- the call ------------------------------------------------------------------------

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[Tool] = (),
        max_tokens: int = 1024,
    ) -> Response:
        if self.tenant.budget_usd and self.spent_usd >= self.tenant.budget_usd:
            self._log(None, {}, ["budget"])
            raise QuotaExceeded(
                f"{self.tenant.name}: monthly budget of {self.tenant.budget_usd} USD spent"
            )
        p = Pseudonymizer(self.vault, self.tenant.fields, self.detector)
        out = self.mask(messages, p)
        sys_out = (p.text(system) if system else "") + NOTE
        text = sys_out + json.dumps([[b.__dict__ for b in m.content] for m in out], default=str)
        limited = self._bucket is not None and self.clock is not None
        if limited and not self._bucket.take(len(text) / 4, self.clock()):
            self._log(None, p.counts, ["rate limit"])
            raise QuotaExceeded(f"{self.tenant.name}: tokens per minute above its quota")
        found = request_checks(_readable(sys_out, out), tuple(self.vault.values.values()))
        if found:
            self._log(None, p.counts, found)
            raise RequestRefused(f"{self.tenant.name}: {', '.join(found)}")
        response = self.inner.complete(out, system=sys_out, tools=tools, max_tokens=max_tokens)
        content = tuple(self._restore_block(b) for b in response.content)
        self.spent_usd += response.cost_usd
        self._log(response, p.counts, [])
        return replace(response, content=content)

    def _log(self, response: Response | None, counts: dict[str, int], findings: list[str]) -> None:
        u = response.usage if response is not None else None
        self.audit.append(
            tenant=self.tenant.name,
            provider=self.provider,
            model=self.model,
            input_tokens=u.prompt_tokens if u else 0,
            output_tokens=u.output_tokens if u else 0,
            cost_usd=round(response.cost_usd, 8) if response is not None else 0.0,
            replaced=dict(sorted(counts.items())),
            findings=findings,
            sent=response is not None,
        )


def _readable(system: str, messages: list[Message]) -> str:
    """What a request says, without the provider's opaque blocks: a signature or an encrypted
    reasoning item is base64 and can contain any string, a credential's prefix included."""
    parts = [system]
    for m in messages:
        for b in m.content:
            if isinstance(b, Text | Thinking):
                parts.append(b.text)
            elif isinstance(b, ToolCall):
                parts.append(json.dumps(b.arguments, ensure_ascii=False))
            elif isinstance(b, ToolResult):
                parts.append(b.content)
    return "\n".join(parts)
