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
    from safetensors.torch import load_file

    out: dict[str, torch.Tensor] = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        out.update(load_file(f))
    return out


def is_quantized(name: str) -> bool:
    return bool(QUANTIZED.search(name)) and "visual" not in name and not name.startswith("mtp.")


def module(name: str) -> str:
    """``layers.3.mlp.up_proj`` for a tensor name with any prefix: the key of its Hessian."""
    return name[name.index("layers.") :].removesuffix(".weight")


def quantization_config(scheme: Scheme) -> dict:
    """The entry of ``config.json`` that tells the engine how the tensors are stored."""
    weights = {"num_bits": scheme.bits, "type": "int", "symmetric": True, "dynamic": False,
               "strategy": "group" if scheme.group else "channel",
               "group_size": scheme.group or None}  # fmt: skip
    return {
        "quant_method": "compressed-tensors", "format": "pack-quantized",
        "quantization_status": "compressed", "ignore": IGNORED,
        "config_groups": {"group_0": {"targets": ["Linear"], "weights": weights,
                                      "input_activations": None, "output_activations": None}},
    }  # fmt: skip


def quantize_tensors(weights: dict[str, torch.Tensor], scheme: Scheme,
                     hessians: Callable[[str], torch.Tensor] | None = None,
                     device: str = "cpu") -> dict[str, torch.Tensor]:  # fmt: skip
    """Every quantized layer as packed integers, scales and shape; the rest unchanged."""
    out: dict[str, torch.Tensor] = {}
    for name, w in weights.items():
        if not is_quantized(name):
            out[name] = w
            continue
        x = w.to(device)
        if scheme.method == "gptq":
            q, scale = gptq(x, hessians(module(name)).to(device), scheme.bits, scheme.group)
        else:
            q, scale = round_groups(x, scheme.bits, scheme.group)
        base = name.removesuffix(".weight")
        out[f"{base}.weight_packed"] = pack(q, scheme.bits).cpu().contiguous()
        out[f"{base}.weight_scale"] = scale.to(torch.bfloat16).cpu().contiguous()
        out[f"{base}.weight_shape"] = torch.tensor(w.shape)
    return out


def rounded_state(weights: dict[str, torch.Tensor], change: Callable[[str, torch.Tensor], torch.Tensor]):  # fmt: skip
    """(name, tensor) of the quantized layers as ``change`` rounds them, for a model in memory."""
    for name, w in weights.items():
        if is_quantized(name):
            yield name, change(name, w)


def text_config(config: dict) -> dict:
    """The language model's config of a multimodal one, as chapter 10 published it."""
    if "text_config" not in config:
        return dict(config)
    return {**config["text_config"], "architectures": ["Qwen3_5ForCausalLM"],
            "tie_word_embeddings": config.get("tie_word_embeddings", True)}  # fmt: skip


def derive(src: str | Path, dst: str | Path, scheme: Scheme | None = None,
           hessians: Callable[[str], torch.Tensor] | None = None,
           mtp_from: str | Path | None = None, device: str = "cpu") -> Path:  # fmt: skip
    """The model of ``src`` in ``dst``: its language model, with ``scheme``'s weights and, from
    ``mtp_from``, the multi-token prediction head."""
    from safetensors.torch import save_file

    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    weights = {k: v for k, v in tensors(src).items() if "visual" not in k}
    if mtp_from is not None:
        weights = {k: v for k, v in weights.items() if not k.startswith("mtp.")}
        weights |= {k: v for k, v in tensors(mtp_from).items() if k.startswith("mtp.")}
        if not any(k.startswith("mtp.") for k in weights):
            raise ValueError(f"{mtp_from} has no mtp.* tensors")
    config = text_config(json.loads((src / "config.json").read_text()))
    if scheme is not None and scheme.method != "fp8":  # fp8 is rounded by the engine as it loads
        weights = quantize_tensors(weights, scheme, hessians, device)
        config["quantization_config"] = quantization_config(scheme)
    save_file({k: v.contiguous() for k, v in weights.items()}, dst / WEIGHTS,
              metadata={"format": "pt"})  # fmt: skip
    (dst / "config.json").write_text(json.dumps(config, indent=1) + "\n")
    for f in src.iterdir():
        rewritten = f.name == "config.json" or "index" in f.name or "preprocessor" in f.name
        if f.suffix in (".json", ".jinja", ".txt") and not rewritten:
            shutil.copy(f, dst / f.name)
    return dst


def fp8_change(name: str, w: torch.Tensor) -> torch.Tensor:
    return fp8(w)


def read_bytes(shape, scheme: Scheme | None, embedding: int = 248_320 * 2048,
               small: int = 18 * 2 * 16 * 2048, columns: int = 2048) -> float:  # fmt: skip
    """Bytes of weights one decode step of the customer's model reads (a calculation): the
    quantized layers in the scheme's bits, the output layer and the small gates in 16.
    ``shape``: ``lab.hardware.roofline.qwen35_2b()``."""
    if scheme is None:
        return shape.matmul_params * 2
    kept = embedding + small
    return kept * 2 + (shape.matmul_params - kept) * scheme.bits_per_weight(columns) / 8
