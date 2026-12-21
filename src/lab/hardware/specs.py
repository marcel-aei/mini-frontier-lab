"""Accelerators as the few numbers a cost calculation needs: a datasheet, not a measurement.

Every accelerator that trains or serves a transformer answers the same two questions: how many
multiplications per second its matrix units do (``flops``, per number format), and how many bytes
per second its main memory delivers to them (``bandwidth``). Their ratio, the *ridge point*, is the
arithmetic intensity (FLOPs per byte moved) above which a kernel is limited by the matrix units
and below which by memory. GPUs and TPUs are two answers to the same calculation: many small
cores with a programmer-managed on-chip memory (GPU), or a few large systolic arrays fed by a
compiler (TPU); the roofline does not care which.

The numbers are dense (no 2:4 sparsity), per chip, from the vendors' datasheets; ``source`` names
each. Prices are not here: they live in ``lab.core.cost.MACHINES`` (``price_per_chip``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lab.core.cost import MACHINES

TERA = 1e12
GB = 1e9


@dataclass(frozen=True)
class Accelerator:
    name: str
    flops: dict[str, float]  # dense FLOP/s per number format
    memory_gb: float  # main memory (HBM or GDDR), GB as the vendor counts it
    bandwidth: float  # main memory, bytes/s
    on_chip_mb: float  # last-level on-chip memory (L2 on a GPU), MB; 0 where not published
    link: float  # bytes/s from one chip to its neighbours (NVLink, TPU ICI, or PCIe), one direction
    kind: str  # "GPU" or "TPU"
    source: str
    # the machine of lab.core.cost that rents one chip, and who rents it at that price
    machine: tuple[str, str] | None = None
    notes: tuple[str, ...] = field(default=())

    def ridge(self, fmt: str = "bf16") -> float:
        """FLOPs per byte at which the matrix units and the memory take the same time."""
        return self.flops[fmt] / self.bandwidth


ACCELERATORS = {
    a.name: a
    for a in (
        Accelerator(
            "L4",
            {"bf16": 121 * TERA, "fp8": 242.5 * TERA},
            24,
            300 * GB,
            48,
            32 * GB,  # PCIe Gen4 x16, no NVLink
            "GPU",
            "https://www.nvidia.com/en-us/data-center/l4/ (datasheet: 242 TFLOPS bf16 and 485 fp8 "
            "with sparsity, half without)",
            machine=("l4-x1", "reference"),
        ),
        Accelerator(
            "A100 80GB",
            {"bf16": 312 * TERA},
            80,
            2039 * GB,
            40,
            300 * GB,  # NVLink 3: 600 GB/s both directions
            "GPU",
            "https://www.nvidia.com/en-us/data-center/a100/ (SXM; no fp8 units)",
            machine=("a100-x1", "reference"),
        ),
        Accelerator(
            "H100 80GB",
            {"bf16": 989.4 * TERA, "fp8": 1978.9 * TERA},
            80,
            3350 * GB,
            50,
            450 * GB,  # NVLink 4: 900 GB/s both directions
            "GPU",
            "https://www.nvidia.com/en-us/data-center/h100/ (SXM; the datasheet lists the "
            "sparse figures, 1,979 bf16 and 3,958 fp8 TFLOPS: half of each is dense)",
            machine=("gpu-h100-sxm/1gpu-16vcpu-200gb", "nebius"),
        ),
        Accelerator(
            "B200",
            {"bf16": 2250 * TERA, "fp8": 4500 * TERA, "fp4": 9000 * TERA},
            180,
            8000 * GB,
            0,  # not published
            900 * GB,  # NVLink 5: 1.8 TB/s both directions
            "GPU",
            "https://www.nvidia.com/en-us/data-center/dgx-b200/ (HGX B200 at 1,000 W, dense)",
            machine=None,  # no price in lab.core.cost: a datasheet for comparison only
        ),
        Accelerator(
            "TPU v5e",
            {"bf16": 197 * TERA, "int8": 394 * TERA},
            16,
            819 * GB,
            0,  # not published
            200 * GB,  # ICI 1,600 Gbit/s
            "TPU",
            "https://cloud.google.com/tpu/docs/v5e",
            machine=("tpu-v5e-x1", "reference"),
        ),
        Accelerator(
            "TPU v6e",
            {"bf16": 918 * TERA, "int8": 1836 * TERA},
            32,
            1640 * GB,
            0,  # not published
            448 * GB,  # ICI 3,584 Gbit/s
            "TPU",
            "https://cloud.google.com/tpu/docs/v6e",
            machine=("tpu-v6e-x1", "reference"),
        ),
    )
}

# Chapter 14 measures it beside the H100; lesson 12.2's comparison is about the cards above.
L40S = Accelerator(
    "L40S 48GB",
    {"bf16": 362 * TERA, "fp8": 733 * TERA},
    48,
    864 * GB,
    0,  # not on the datasheet
    32 * GB,  # PCIe Gen4 x16, no NVLink
    "GPU",
    "https://www.nvidia.com/en-us/data-center/l40s/ (dense; GDDR6)",
    machine=("gpu-l40s-a/1gpu-8vcpu-32gb", "nebius"),
)


def price_per_chip(acc: Accelerator) -> float | None:
    """USD per chip hour from ``lab.core.cost.MACHINES`` (on demand), or None where
    the course has no price for it."""
    if acc.machine is None:
        return None
    m = MACHINES[acc.machine]
    return m.on_demand / max(m.gpus, 1)
