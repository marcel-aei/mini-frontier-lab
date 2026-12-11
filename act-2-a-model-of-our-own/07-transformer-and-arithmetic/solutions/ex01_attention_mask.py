"""Exercise 07.1: what changes when the causal mask is removed?

The tempting prediction is: every position except the last. Without the mask, position i also
reads the positions after it, so its vector changes; the last position has no later position to
read. That holds for one layer only. In the second layer the last position reads the keys and
values of the earlier positions, and those were computed from vectors that the first layer
already changed. With four layers, every position changes, the last one included. Checked here
twice: after the first layer the last position is unchanged, at the output it is not.

A model trained with the mask cannot be run without it: at position i the training objective,
predict byte i + 1, would let it read the answer. The model is written out as in lesson 07.1,
with the mask as a switch and the number of layers as a parameter.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex01_attention_mask.py
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from lab.model import examples as ex


def make_gpt(model):
    cfg, W = model.cfg, {k: v.detach() for k, v in model.state_dict().items()}
    H, dh = cfg.n_heads, cfg.d_model // cfg.n_heads

    def rms_norm(x, w):
        return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w

    def rope(x):
        pos = torch.arange(x.shape[1], dtype=torch.float64)[:, None]
        theta = 10000.0 ** (-torch.arange(0, dh, 2, dtype=torch.float64) / dh)
        cos, sin = (pos * theta).cos().float(), (pos * theta).sin().float()
        x1, x2 = x[..., : dh // 2], x[..., dh // 2 :]
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def attention(x, layer, causal):
        p = f"blocks.{layer}.attn."
        q, k, v = ((x @ W[p + n + ".weight"].T).view(len(x), H, dh).transpose(0, 1) for n in "qkv")
        scores = rope(q) @ rope(k).transpose(1, 2) / math.sqrt(dh)
        if causal:
            future = torch.ones(len(x), len(x), dtype=torch.bool).triu(1)
            scores = scores.masked_fill(future, float("-inf"))
        out = (scores.softmax(dim=-1) @ v).transpose(0, 1).reshape(len(x), cfg.d_model)
        return out @ W[p + "o.weight"].T

    def swiglu(x, layer):
        p = f"blocks.{layer}.mlp."
        gate = F.silu(x @ W[p + "gate.weight"].T)
        return (gate * (x @ W[p + "up.weight"].T)) @ W[p + "down.weight"].T

    def gpt(tokens, causal=True, layers=cfg.n_layers):
        x = W["embed.weight"][tokens]
        for layer in range(layers):
            x = x + attention(rms_norm(x, W[f"blocks.{layer}.norm1.weight"]), layer, causal)
            x = x + swiglu(rms_norm(x, W[f"blocks.{layer}.norm2.weight"]), layer)
        return rms_norm(x, W["norm.weight"]) @ W["unembed.weight"].T

    return gpt


def main() -> None:
    model = ex.docs_model()[0]
    gpt = make_gpt(model)
    text = "Error E-822\nE-822 · Outdoor sensor open circuit."
    tokens = torch.tensor(list(text.encode()))
    masked, unmasked = gpt(tokens), gpt(tokens, causal=False)
    with torch.no_grad():
        assert (masked - model(tokens[None]).logits[0]).abs().max() < 1e-4
    one = (gpt(tokens, layers=1) - gpt(tokens, causal=False, layers=1)).abs().max(dim=-1).values
    print(
        f"after layer 0: {int((one > 1e-4).sum())} of {len(tokens)} positions changed; the last by {one[-1]:.1e}"
    )
    assert (one[:-1] > 1e-4).all() and one[-1] < 1e-4

    change = (masked - unmasked).abs().max(dim=-1).values
    print(
        f"at the output: {int((change > 1e-4).sum())} of {len(tokens)} positions changed; the last by {change[-1]:.2f}"
    )
    assert (change > 1e-4).all()


if __name__ == "__main__":
    main()
