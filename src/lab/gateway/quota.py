"""Rate limits and quotas per tenant: one application's burst must not take the others' capacity.

Every application of the customer that calls a model goes through the gateway: the chat app of
chapter 02, the search of chapter 03, the support agent of chapters 04 to 06, and soon the
installer batches. The provider grants the customer's account one limit, in tokens per minute, for
all of them together. Without a quota per tenant the first application that sends more than usual,
a batch import or an agent stuck in a loop, takes the capacity of the others, and their requests
fail with HTTP 429.

``TokenBucket`` is the limit the gateway applies to each tenant: a bucket of ``capacity`` tokens
that refills at ``rate`` tokens per second; a request that finds too few tokens is refused at once
instead of queueing at the provider. ``share_minutes`` calculates, minute by minute, which share
of each tenant's demand the provider serves, with and without quotas. It is a calculation on an
assumed day of traffic, not a measurement.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TokenBucket:
    rate: float  # tokens per second
    capacity: float
    level: float = -1.0
    last: float = 0.0

    def __post_init__(self) -> None:
        raise NotImplementedError("__post_init__")

    def take(self, tokens: float, now: float) -> bool:
        """Take ``tokens`` at time ``now`` (seconds); False if the bucket holds too few."""
        raise NotImplementedError("take")


@dataclass(frozen=True)
class Tenant:
    """An application of the customer behind the gateway."""

    name: str
    tokens_per_minute: float  # its quota; 0 means no quota
    budget_usd: float = 0.0  # per month; 0 means no budget
    fields: dict[str, str] = field(default_factory=dict)  # JSON key -> kind of personal data


def share_minutes(
    demand: dict[str, list[float]], capacity: float, quotas: dict[str, float] | None = None
) -> dict[str, tuple[float, float]]:
    """(tokens served, tokens asked) per tenant over all minutes.

    ``demand`` holds each tenant's tokens per minute. In a minute that asks for more than
    ``capacity``, the provider serves every tenant the same share of what reaches it. With
    ``quotas`` the gateway first refuses what a tenant asks above its quota, so only the rest
    reaches the provider.
    """
    raise NotImplementedError("share_minutes")
