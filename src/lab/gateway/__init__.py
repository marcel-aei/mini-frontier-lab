"""The gateway between the customer's applications and the model providers (lessons 06.5, 06.6).

>>> from lab.gateway import Pseudonymizer, Vault
>>> p = Pseudonymizer(Vault(b"tenant key"))
>>> p.text("Customer: Anna Okafor, phone +49 151 2345678")  # doctest: +SKIP
'Customer: [PERSON_...], phone [PHONE_...]'
"""

from lab.gateway.audit import AuditLog
from lab.gateway.batches import Batch, BatchResult, Value, check, leaked, make_batch, make_batches
from lab.gateway.gateway import ENV_FIELDS, Gateway, QuotaExceeded, RequestRefused
from lab.gateway.guard import (
    CATCHABLE,
    OMISSIONS,
    Blocked,
    check_emails,
    check_writes,
    request_checks,
)
from lab.gateway.pii import KINDS, NOTE, RULES, TOKEN, Detector, Pseudonymizer, Span, Vault, restore
from lab.gateway.quota import Tenant, TokenBucket, share_minutes

__all__ = [
    "CATCHABLE",
    "ENV_FIELDS",
    "KINDS",
    "NOTE",
    "OMISSIONS",
    "RULES",
    "TOKEN",
    "AuditLog",
    "Batch",
    "BatchResult",
    "Blocked",
    "Detector",
    "Gateway",
    "Pseudonymizer",
    "QuotaExceeded",
    "RequestRefused",
    "Span",
    "Tenant",
    "TokenBucket",
    "Value",
    "Vault",
    "check",
    "check_emails",
    "check_writes",
    "leaked",
    "make_batch",
    "make_batches",
    "request_checks",
    "restore",
    "share_minutes",
]
