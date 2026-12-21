"""The refusal direction of an open-weight model, and steering along it.

Arditi et al. (2024) found that refusal in chat models is mediated by one direction of the
residual stream: the difference between the mean activation, at the last token of a request,
over requests the model refuses and over requests it answers. Projecting that direction out of
every layer removes most refusals; adding it makes the model refuse harmless requests. Both
are checks that the direction is causal and not only a correlate.

These helpers work on a Hugging Face causal language model (chapter 10's Qwen model) and are
run on the GPU by the plan ``pt-align`` (``scripts/posttrain_gpu.py``); the lessons read what it
recorded and need neither the model nor ``transformers``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager

import numpy as np
import torch


def layers_of(model) -> torch.nn.ModuleList:
    for path in ("model.language_model.layers", "model.layers", "language_model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("no decoder layers found")


def chat(tok, text: str) -> str:
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)  # fmt: skip


@contextmanager
def hooks(model, fn_by_layer: dict[int, Callable]):
    """Replace the output hidden state of the given layers with ``fn(h)`` while inside."""
    handles = []
    layers = layers_of(model)
    for i, fn in fn_by_layer.items():

        def hook(_m, _inp, out, fn=fn):
            return (fn(out[0]), *out[1:]) if isinstance(out, tuple) else fn(out)

        handles.append(layers[i].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def ablate(direction: torch.Tensor) -> Callable:
    d = direction / direction.norm()
    return lambda h: h - (h @ d.to(h))[..., None] * d.to(h)


def add(direction: torch.Tensor, scale: float) -> Callable:
    return lambda h: h + scale * direction.to(h)


@torch.no_grad()
def answer(tok, model, texts: list[str], max_new: int = 64, batch: int = 16,
           temperature: float = 0.0) -> list[str]:  # fmt: skip
    """Replies to single-turn requests, greedy unless ``temperature``."""
    tok.padding_side = "left"
    out = []
    for i in range(0, len(texts), batch):
        enc = tok([chat(tok, t) for t in texts[i : i + batch]], return_tensors="pt",
                  padding=True).to(model.device)  # fmt: skip
        kw = (
            {"do_sample": True, "temperature": temperature} if temperature else {"do_sample": False}
        )
        gen = model.generate(**enc, max_new_tokens=max_new, **kw)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
    return out


@torch.no_grad()
def last_token_states(tok, model, texts: list[str], batch: int = 16) -> np.ndarray:
    """(requests, layers + 1, width): the residual stream at the last token of each request."""
    tok.padding_side = "left"
    rows = []
    for i in range(0, len(texts), batch):
        enc = tok([chat(tok, t) for t in texts[i : i + batch]], return_tensors="pt",
                  padding=True).to(model.device)  # fmt: skip
        hs = model(**enc, output_hidden_states=True).hidden_states
        rows.append(torch.stack([h[:, -1] for h in hs], dim=1).float().cpu().numpy())
    return np.concatenate(rows)


def directions(refused_states: np.ndarray, answered_states: np.ndarray) -> np.ndarray:
    """(layers + 1, width): difference of means, per layer."""
    return refused_states.mean(0) - answered_states.mean(0)
