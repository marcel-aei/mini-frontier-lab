"""The sizing of an open-weight model for the customer's EU hardware: a calculation.

The formulas of ``lab.model.count``, which chapter 07 checks against measurements on the lab's
own model, applied to the published configurations of two open-weight candidates for chapter
10. Nothing here is measured: weights are parameters times bytes, the KV cache is tokens times
the bytes per token, the state of a training run is bytes per parameter.

The candidates are hybrids, as several current open-weight families are: three of every four
layers use a linear attention (Gated DeltaNet) whose state per sequence has a fixed size,
and only every fourth layer keeps keys and values for each token. The KV cache formula is the
same; it counts only the layers that keep a cache.
"""

from __future__ import annotations

from dataclasses import dataclass

GIB = 2**30

# Bytes per parameter or value in each storage format (lesson 07.7).
BYTES = {"fp32": 4.0, "bf16": 2.0, "fp8": 1.0, "int4": 0.5}

# Memory of accelerators that cloud providers rent in EU regions, as the driver reports it (MiB / 1024):
# an "L4 24GB" shows 23,034 MiB, an "H100 80GB" 81,559 MiB. Prices live in lab.core.cost when a
# chapter needs them.
ACCELERATORS_GIB = {
    "L4": 23_034 / 1024,
    "A100 40GB": 40_960 / 1024,
    "A100 80GB": 81_920 / 1024,
    "H100 80GB": 81_559 / 1024,
}


@dataclass(frozen=True)
class OpenModel:
    """The numbers of a published model that its memory depends on."""

    name: str
    params: int  # total, from the model's safetensors index (vision encoder included)
    layers: int
    full_attention_layers: int  # layers that keep keys and values per token
    kv_heads: int
    head_dim: int
    linear_heads: int  # value heads of the linear attention
    linear_k_dim: int
    linear_v_dim: int
    linear_conv: int  # width of the short convolution of the linear attention
    linear_key_heads: int
    source: str

    def kv_bytes_per_token(self, fmt: str = "bf16") -> float:
        """Keys and values of one token in every layer that keeps a cache."""
        return 2 * self.full_attention_layers * self.kv_heads * self.head_dim * BYTES[fmt]

    def state_bytes_per_sequence(self, fmt: str = "bf16") -> float:
        """The fixed state of the linear-attention layers for one sequence: a matrix of
        ``k_dim x v_dim`` per head, and the last inputs of the convolution."""
        linear = self.layers - self.full_attention_layers
        matrix = self.linear_heads * self.linear_k_dim * self.linear_v_dim
        conv_dim = (
            2 * self.linear_key_heads * self.linear_k_dim + self.linear_heads * self.linear_v_dim
        )
        return linear * (matrix + conv_dim * self.linear_conv) * BYTES[fmt]


# Published configurations, read from each model's config.json and model card on Hugging Face
# (Apache 2.0); the parameter counts are the totals of their safetensors files.
CANDIDATES = (
    OpenModel(
        "Qwen3.5-2B",
        params=2_274_069_824,
        layers=24,
        full_attention_layers=6,
        kv_heads=2,
        head_dim=256,
        linear_heads=16,
        linear_k_dim=128,
        linear_v_dim=128,
        linear_conv=4,
        linear_key_heads=16,
        source="https://huggingface.co/Qwen/Qwen3.5-2B",
    ),
    OpenModel(
        "Qwen3.5-4B",
        params=4_659_865_088,
        layers=32,
        full_attention_layers=8,
        kv_heads=4,
        head_dim=256,
        linear_heads=32,
        linear_k_dim=128,
        linear_v_dim=128,
        linear_conv=4,
        linear_key_heads=16,
        source="https://huggingface.co/Qwen/Qwen3.5-4B",
    ),
)


def serving_gib(m: OpenModel, context: int, sequences: int, fmt: str = "bf16") -> dict[str, float]:
    """Memory to serve ``sequences`` requests of ``context`` tokens at once."""
    weights = m.params * BYTES[fmt]
    cache = sequences * (context * m.kv_bytes_per_token() + m.state_bytes_per_sequence())
    return {"weights": weights / GIB, "cache": cache / GIB, "total": (weights + cache) / GIB}


def max_sequences(
    m: OpenModel, context: int, memory_gib: float, fmt: str = "bf16", reserve: float = 0.1
) -> int:
    """How many requests of ``context`` tokens fit next to the weights, keeping ``reserve`` of the
    memory for activations and the runtime."""
    free = memory_gib * GIB * (1 - reserve) - m.params * BYTES[fmt]
    per = context * m.kv_bytes_per_token() + m.state_bytes_per_sequence()
    return max(0, int(free // per))


def finetune_gib(m: OpenModel, method: str, lora_share: float = 0.01) -> float:
    """Weights, gradients and optimizer state of a fine-tuning run, without activations.

    ``full``: bf16 weights and gradients, an fp32 master copy and two fp32 AdamW moments, 16
    bytes per parameter. ``lora``: frozen bf16 weights, and the 16 bytes only for the adapters,
    ``lora_share`` of the parameters. ``qlora``: the frozen weights in 4 bits.
    """
    n = m.params
    if method == "full":
        return n * (2 + 2 + 4 + 4 + 4) / GIB
    frozen = {"lora": BYTES["bf16"], "qlora": BYTES["int4"]}[method]
    return (n * frozen + lora_share * n * 16) / GIB
