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
        raise NotImplementedError("__post_init__")

    @property
    def provider(self) -> str:
        raise NotImplementedError("provider")

    @property
    def model(self) -> str:
        raise NotImplementedError("model")

    # --- outgoing ------------------------------------------------------------------------

    def _mask_block(self, block, p: Pseudonymizer):
        raise NotImplementedError("_mask_block")

    def mask(self, messages: Sequence[Message], p: Pseudonymizer) -> list[Message]:
        raise NotImplementedError("mask")

    # --- incoming ------------------------------------------------------------------------

    def _restore_block(self, block):
        raise NotImplementedError("_restore_block")

    # --- the call ------------------------------------------------------------------------

    def complete(
        self,
        messages: Sequence[Message],
        *,
        system: str | None = None,
        tools: Sequence[Tool] = (),
        max_tokens: int = 1024,
    ) -> Response:
        raise NotImplementedError("complete")

    def _log(self, response: Response | None, counts: dict[str, int], findings: list[str]) -> None:
        raise NotImplementedError("_log")


def _readable(system: str, messages: list[Message]) -> str:
    """What a request says, without the provider's opaque blocks: a signature or an encrypted
    reasoning item is base64 and can contain any string, a credential's prefix included."""
    raise NotImplementedError("_readable")
