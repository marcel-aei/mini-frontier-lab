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
    "https://platform.claude.com/docs/en/api/claude-on-vertex-ai",  # multi-region "eu", +10 %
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


# --- GPU machines (chapter 09 on), per GCP region or per provider ------------------------------

GPU_AS_OF = "2026-12-11"
GPU_SOURCES = {
    "us-central1": "https://cloud.google.com/products/compute/pricing/accelerator-optimized",
    "europe-west4": "https://gcloud-compute.com/a3-highgpu-8g.html, g2-standard-8.html, "
    "a2-ultragpu-1g.html (checked 2026-12-20), "
    "a3-highgpu-2g.html and n2-standard-8.html "
    "(third-party list of GCP prices; check in the console before a run)",
    "nebius": "https://nebius.com/prices and https://docs.nebius.com/compute/resources/pricing "
    "(on demand per GPU hour, 16 vCPU and 200 GB per GPU; H100 checked 2026-12-13, H200 "
    "2026-12-21; preemptible prices move with demand and are not used)",
    "tpu": "https://cloud.google.com/tpu/pricing (on demand per chip hour; the page publishes "
    "no Spot price, so none is used; checked 2026-12-20)",
}


@dataclass(frozen=True)
class MachinePrice:
    """USD per hour for a whole machine, GPUs included. ``region`` is a GCP region, or the key
    of another provider that charges the same everywhere; ``spot`` is None without Spot."""

    machine: str
    gpus: int
    gpu: str
    on_demand: float
    spot: float | None
    region: str


MACHINES: dict[tuple[str, str], MachinePrice] = {
    (m.machine, m.region): m
    for m in (
        MachinePrice("a3-highgpu-8g", 8, "H100 80GB", 88.49, 52.70, "us-central1"),
        MachinePrice("a3-highgpu-8g", 8, "H100 80GB", 112.54, 67.50, "europe-west4"),
        # two H100: for a project whose quota allows two (gcloud-compute.com for both regions)
        MachinePrice("a3-highgpu-2g", 2, "H100 80GB", 22.1225, 13.1751, "us-central1"),
        MachinePrice("a3-highgpu-2g", 2, "H100 80GB", 28.1351, 16.8741, "europe-west4"),
        MachinePrice("a2-ultragpu-8g", 8, "A100 80GB", 40.55, 24.07, "us-central1"),
        MachinePrice("a2-ultragpu-1g", 1, "A100 80GB", 5.07, 3.01, "us-central1"),
        MachinePrice("a2-ultragpu-1g", 1, "A100 80GB", 5.5809, 3.0359, "europe-west4"),
        MachinePrice("g2-standard-8", 1, "L4", 0.85, 0.51, "us-central1"),
        MachinePrice("g2-standard-8", 1, "L4", 0.90, 0.54, "europe-west4"),
        MachinePrice("g2-standard-4", 1, "L4", 0.71, 0.42, "us-central1"),
        # no GPU: data preparation (gcloud-compute.com for both regions)
        MachinePrice("n2-standard-8", 0, "none", 0.3885, 0.233, "us-central1"),
        MachinePrice("n2-standard-8", 0, "none", 0.4277, 0.1507, "europe-west4"),
        # Nebius: machine = platform/preset, one price in every region that has the platform
        MachinePrice("gpu-h100-sxm/8gpu-128vcpu-1600gb", 8, "H100 80GB", 36.00, None, "nebius"),
        MachinePrice("gpu-h100-sxm/1gpu-16vcpu-200gb", 1, "H100 80GB", 4.50, None, "nebius"),
        # H200: the H100's chip with 141 GB at 4.8 TB/s, for when no H100 machine is free
        MachinePrice("gpu-h200-sxm/8gpu-128vcpu-1600gb", 8, "H200 141GB", 43.20, None, "nebius"),
        MachinePrice("gpu-h200-sxm/1gpu-16vcpu-200gb", 1, "H200 141GB", 5.40, None, "nebius"),
        # TPU: one chip, on demand only (chapter 12 compares them by calculation, nothing runs)
        MachinePrice("ct5lp-hightpu-1t", 1, "TPU v5e", 1.56, None, "europe-west4"),
        MachinePrice("ct5lp-hightpu-1t", 1, "TPU v5e", 1.20, None, "us-central1"),
        MachinePrice("ct6e-standard-1t", 1, "TPU v6e", 2.97, None, "europe-west4"),
    )
}


def machine_price(machine: str, region: str, spot: bool = True) -> float:
    """USD per hour. Regions without an entry are refused rather than guessed."""
    if (machine, region) not in MACHINES:
        raise KeyError(f"No price for {machine} in {region} (lab.core.cost.MACHINES, {GPU_AS_OF}).")
    m = MACHINES[(machine, region)]
    if spot and m.spot is None:
        raise ValueError(f"{machine} in {region} has no Spot price: rent it on demand.")
    return m.spot if spot else m.on_demand
