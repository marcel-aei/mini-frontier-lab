"""The customer's model as a production engine loads it: a directory of tensors and a config.

``derive`` copies a published model and changes what a lesson measures: the linear layers in
another format (``lab.infer.quant``, written in the *compressed-tensors* layout that vLLM reads),
or the draft head of the base model added to the post-trained one (``graft_mtp``), which chapter
10's pipeline did not keep.

Which layers are quantized is a decision of its own. ``QUANTIZED`` lists the projections of the
MLP, of the full attention and of the linear attention. Two things stay in bf16: the two small
projections of the linear attention's gates (``in_proj_a`` and ``in_proj_b``, 16 outputs each, a
thousandth of the weights), and the embedding, which this model also uses as its output layer:
508 million of the 1.9 billion weights a decode step reads (``read_bytes``).
"""

from __future__ import annotations

import json
import re
import shutil
from collections.abc import Callable
from pathlib import Path

import torch

from lab.infer.quant import Scheme, fp8, gptq, pack, round_groups

QUANTIZED = re.compile(
    r"layers\.\d+\.(mlp\.(gate|up|down)_proj|self_attn\.[qkvo]_proj"
    r"|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))\.weight$"
)
IGNORED = ["lm_head", r"re:.*in_proj_a$", r"re:.*in_proj_b$", r"re:.*in_proj_ba$", r"re:.*mtp.*"]
WEIGHTS = "model.safetensors"


def tensors(model_dir: str | Path) -> dict[str, torch.Tensor]:
    raise NotImplementedError


def is_quantized(name: str) -> bool:
    raise NotImplementedError


def module(name: str) -> str:
    """``layers.3.mlp.up_proj`` for a tensor name with any prefix: the key of its Hessian."""
    raise NotImplementedError


def quantization_config(scheme: Scheme) -> dict:
    """The entry of ``config.json`` that tells the engine how the tensors are stored."""
    raise NotImplementedError


def quantize_tensors(weights: dict[str, torch.Tensor], scheme: Scheme,
                     hessians: Callable[[str], torch.Tensor] | None = None,
                     device: str = "cpu") -> dict[str, torch.Tensor]:  # fmt: skip
    """Every quantized layer as packed integers, scales and shape; the rest unchanged."""
    raise NotImplementedError


def rounded_state(weights: dict[str, torch.Tensor], change: Callable[[str, torch.Tensor], torch.Tensor]):  # fmt: skip
    """(name, tensor) of the quantized layers as ``change`` rounds them, for a model in memory."""
    raise NotImplementedError


def text_config(config: dict) -> dict:
    """The language model's config of a multimodal one, as chapter 10 published it."""
    raise NotImplementedError


def derive(src: str | Path, dst: str | Path, scheme: Scheme | None = None,
           hessians: Callable[[str], torch.Tensor] | None = None,
           mtp_from: str | Path | None = None, device: str = "cpu") -> Path:  # fmt: skip
    """The model of ``src`` in ``dst``: its language model, with ``scheme``'s weights and, from
    ``mtp_from``, the multi-token prediction head."""
    raise NotImplementedError


def fp8_change(name: str, w: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


def read_bytes(shape, scheme: Scheme | None, embedding: int = 248_320 * 2048,
               small: int = 18 * 2 * 16 * 2048, columns: int = 2048) -> float:  # fmt: skip
    """Bytes of weights one decode step of the customer's model reads (a calculation): the
    quantized layers in the scheme's bits, the output layer and the small gates in 16.
    ``shape``: ``lab.hardware.roofline.qwen35_2b()``."""
    raise NotImplementedError
