"""The cost of a request, to the cent.

.. math::

    C = \\frac{n_\\text{in} p_\\text{in} + n_\\text{cw} p_\\text{cw} + n_\\text{cr} p_\\text{cr}
        + n_\\text{out} p_\\text{out}}{10^6}

``n_in`` are uncached input tokens, ``n_cw`` tokens written to the cache, ``n_cr`` tokens read
from the cache, ``n_out`` output tokens including thinking. Prices ``p`` in USD per million tokens.

The price table is a snapshot (``AS_OF``). Prices change often: before publishing a lesson, check the
sources in ``SOURCES`` and update the table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover
    from lab.clients.base import Usage

AS_OF = "2026-12-09"

SOURCES = {
    "anthropic": "https://platform.claude.com/docs/en/about-claude/pricing",
    "openai": "https://developers.openai.com/api/docs/pricing",
    "gemini": "https://ai.google.dev/gemini-api/docs/pricing",
}


@dataclass(frozen=True)
class Price:
    """USD per 1 million tokens."""

    provider: str
    input: float
    output: float
    cache_read: float
    cache_write: float
    note: str = ""


PRICES: dict[str, Price] = {
    # Anthropic: cache writes cost 1.25x input (5-minute TTL), reads see table.
    "claude-opus-5-5": Price("anthropic", 4.00, 20.00, 0.20, 5.00),
    "claude-sonnet-5-5": Price("anthropic", 2.00, 10.00, 0.10, 2.50),
    "claude-haiku-5-5": Price(
        "anthropic", 0.10, 0.50, 0.01, 0.125, note="up to 100K prompt tokens, 0.50/2.50 above"
    ),
    # OpenAI: automatic caching. From GPT-5.6 on, writes cost 1.25x input with the default
    # 30-minute lifetime (2.5x for 12 hours): developers.openai.com/api/docs/guides/prompt-caching
    "gpt-6.2-astra": Price("openai", 8.00, 40.00, 0.40, 10.00, note="up to 272K input tokens"),
    "gpt-6.2-sol": Price("openai", 2.00, 10.00, 0.10, 2.50, note="up to 272K input tokens"),
    "gpt-6-luna": Price("openai", 0.10, 0.50, 0.01, 0.125),
    # Gemini: implicit caching, no surcharge for writes (storage cost ignored).
    "gemini-4-carbon": Price("gemini", 4.00, 20.00, 0.20, 4.00),
    "gemini-3.8-flash": Price(
        "gemini", 0.75, 3.75, 0.075, 0.75, note="price valid until 2026-12-31, doubles from 2027"
    ),
    "gemini-3.5-flash-lite": Price("gemini", 0.30, 2.50, 0.03, 0.30),
    # Embedding models bill input tokens only.
    "text-embedding-3-small": Price("openai", 0.02, 0.0, 0.0, 0.02, note="embeddings, no cache"),
    "gemini-embedding-001": Price("gemini", 0.15, 0.0, 0.0, 0.15, note="embeddings, no cache"),
    # Local models and the fake LLM cost nothing but electricity.
    "fake": Price("fake", 0.0, 0.0, 0.0, 0.0),
    "local": Price("local", 0.0, 0.0, 0.0, 0.0),
}

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "gemini": "gemini-3.5-flash-lite",
}


# --- the frontier model on an EU endpoint (chapter 11) ------------------------------------------
# The provider's own API offers no EU location (Anthropic: inference_geo "global" or "us"); the
# cloud platforms do, at a premium on every token price over their global endpoints.
EU_ENDPOINT_AS_OF = "2026-12-18"
EU_ENDPOINT_SOURCES = (
    "https://platform.claude.com/docs/en/build-with-claude/data-residency",
    "https://platform.claude.com/docs/en/about-claude/pricing",  # regional endpoints, +10 %
)
EU_ENDPOINT_FACTOR = 1.1


def price_for(model: str) -> Price:
    if model in PRICES:
        return PRICES[model]
    raise KeyError(f"No price for {model!r}. Add it to lab.core.cost.PRICES (as of {AS_OF}).")


def cost_usd(usage: Usage, model: str) -> float:
    """Cost of a single response in USD."""
    p = price_for(model)
    total = (
        usage.input_tokens * p.input
        + usage.cache_write_tokens * p.cache_write
        + usage.cache_read_tokens * p.cache_read
        + usage.output_tokens * p.output
    )
    return total / 1_000_000


def cost_per_million_requests(
    model: str, n_in: int, n_out: int, cached_fraction: float = 0.0
) -> float:
    """Cost of one million identical requests, handy for back-of-the-envelope math."""
    p = price_for(model)
    n_cached = n_in * cached_fraction
    per_request = ((n_in - n_cached) * p.input + n_cached * p.cache_read + n_out * p.output) / 1e6
    return per_request * 1_000_000


# --- GPU machines (chapter 09 on) ---------------------------------------------------------------

# What the course rents, at Nebius: every cost of a run is priced here, on demand. A price that
# moves with demand cannot price a comparison, so the preemptible one is only a published floor.
GPU_AS_OF = "2026-12-22"
GPU_SOURCES = {
    "nebius": "https://nebius.com/prices and https://docs.nebius.com/compute/resources/pricing "
    "(on demand; H100, L40S and CPU checked 2026-12-22, H200 2026-12-21)",
    "reference": "list prices in the EU of accelerators the course compares but does not rent, for "
    "the calculations of chapters 12 and 13 only: https://gcloud-compute.com/g2-standard-8.html, "
    "a2-ultragpu-1g.html (third-party list) and https://cloud.google.com/tpu/pricing "
    "(checked 2026-12-20)",
}


@dataclass(frozen=True)
class MachinePrice:
    """USD per hour on demand for a whole machine, GPUs included. ``where`` is the key of the
    provider that charges it."""

    machine: str
    gpus: int
    gpu: str
    on_demand: float
    where: str


H100_X8 = "gpu-h100-sxm/8gpu-128vcpu-1600gb"
H100_X1 = "gpu-h100-sxm/1gpu-16vcpu-200gb"

MACHINES: dict[tuple[str, str], MachinePrice] = {
    (m.machine, m.where): m
    for m in (
        # machine = platform/preset, one price in every region that has the platform
        MachinePrice(H100_X8, 8, "H100 80GB", 36.00, "nebius"),
        MachinePrice(H100_X1, 1, "H100 80GB", 4.50, "nebius"),
        # H200: the H100's chip with 141 GB at 4.8 TB/s, for when no H100 machine is free
        MachinePrice("gpu-h200-sxm/8gpu-128vcpu-1600gb", 8, "H200 141GB", 43.20, "nebius"),
        MachinePrice("gpu-h200-sxm/1gpu-16vcpu-200gb", 1, "H200 141GB", 5.40, "nebius"),
        # L40S: 1.35 for the GPU, 0.0032 per GiB of memory, 0.012 per vCPU (Intel) or 0.010 (AMD)
        MachinePrice("gpu-l40s-a/1gpu-8vcpu-32gb", 1, "L40S 48GB", 1.55, "nebius"),
        MachinePrice("gpu-l40s-d/1gpu-16vcpu-96gb", 1, "L40S 48GB", 1.82, "nebius"),
        # no GPU, for data preparation: 0.015 per vCPU, 0.0045 per GiB of memory
        MachinePrice("cpu-d3/8vcpu-32gb", 0, "none", 0.264, "nebius"),
        MachinePrice("cpu-d3/4vcpu-16gb", 0, "none", 0.132, "nebius"),
        # not rented by the course: reference prices for calculations
        MachinePrice("l4-x1", 1, "L4", 0.90, "reference"),
        MachinePrice("a100-x1", 1, "A100 80GB", 5.5809, "reference"),
        MachinePrice("tpu-v5e-x1", 1, "TPU v5e", 1.56, "reference"),
        MachinePrice("tpu-v6e-x1", 1, "TPU v6e", 2.97, "reference"),
    )
}

# The lowest price per GPU hour Nebius publishes for a preemptible H100 ("from"): the price of the
# moment moves with demand and is not capped by the on-demand price.
PREEMPTIBLE_H100_FROM = 0.79
# What nanochat's README charges itself for eight H100 ("~$3/GPU/hr, an 8XH100 node is ~$24/hr")
NANOCHAT_NODE_PER_HOUR = 24.0


def machine_price(machine: str, where: str = "nebius") -> float:
    """USD per hour on demand. Machines without an entry are refused rather than guessed."""
    if (machine, where) not in MACHINES:
        raise KeyError(f"No price for {machine} at {where} (lab.core.cost.MACHINES, {GPU_AS_OF}).")
    return MACHINES[(machine, where)].on_demand
