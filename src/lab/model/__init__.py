"""A model of our own: a GPT from scratch, its arithmetic, its formats, and what it computes.

>>> from lab.model import GPT, GPTConfig, param_count
>>> param_count(GPTConfig(vocab=256, d_model=128, n_layers=4, n_heads=4, max_seq=256))
869504
"""

from lab.model.count import (
    activation_bytes,
    compare,
    forward_flops,
    kv_cache_bytes,
    param_count,
    state_bytes,
    train_flops,
)
from lab.model.gpt import GPT, GPTConfig

__all__ = [
    "GPT",
    "GPTConfig",
    "activation_bytes",
    "compare",
    "forward_flops",
    "kv_cache_bytes",
    "param_count",
    "state_bytes",
    "train_flops",
]
