"""Exercise 09.10: the trained latent attention's scores by absorption.

Each head's score is the sum of two dot products over the width d_h + d_r: the query's content
part against the head's key k = W_K c, and the rotary query against the shared rotary key.
Absorption moves W_K onto the query, q . (W_K c) = (W_K^T q) . c, so the content part needs
only the cached latent c (32 numbers) and the rotary part the cached rotary key (16 numbers):
48 numbers per token, 12,288 for a window of 256 tokens in this block, against 65,536 that
full attention would cache for its keys and values. The reconstruction is exact up to
float32 rounding: the largest difference of the attention probabilities is below 1e-6, and
not a single key of width 32 was computed. The query side pays instead: W_K^T q is one more
small product per query and head, which is why absorption pays at generation, where one query
meets many cached tokens.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex10_absorbed_scores.py
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from lab.model.gpt import apply_rope
from lab.pretrain import data
from lab.pretrain import examples as ex


def main() -> None:
    model = ex.record("attn-mla-s0").model()
    cfg = model.cfg
    x = torch.as_tensor(data.replay_data().val[:256], dtype=torch.long)[None]
    seen = {}
    with torch.no_grad():
        model(x, hooks={"block0.attn_pattern": lambda t: seen.setdefault("p", t)})
        h = model.embed(x)
        attn = model.blocks[0].attn
        a = model.blocks[0].norm1(h)
        b, s, _ = a.shape
        heads, dh, dr = cfg.n_heads, cfg.d_head, cfg.rotary_dim
        latent = attn.kv_norm(attn.kv_down(a))[0]  # (s, r): the cache, part one
        cos, sin = model.rope_cos[:s], model.rope_sin[:s]
        norm = F.rms_norm  # the queries and the rotary key are normalized per head (qk_norm)
        k_rope = apply_rope(norm(attn.k_rope(a), (dr,))[:, None], cos, sin)[0, 0]  # part two
        q = norm(attn.q(a).view(s, heads, dh).transpose(0, 1), (dh,))  # (h, s, d_h)
        q_rope = norm(attn.q_rope(a).view(b, s, heads, dr).transpose(1, 2), (dr,))
        q_rope = apply_rope(q_rope, cos, sin)[0]
        w_k = attn.k_up.weight.view(heads, dh, -1)  # (h, d_h, r): every head's key map
        q_latent = q @ w_k  # absorption: (h, s, r)
        scores = (q_latent @ latent.T + q_rope @ k_rope.T) / math.sqrt(dh + dr)
        mask = torch.ones(s, s, dtype=torch.bool).tril()
        probs = scores.masked_fill(~mask, float("-inf")).softmax(-1)
    diff = (probs - seen["p"][0]).abs().max().item()
    cached = latent.numel() + k_rope.numel()
    print(f"largest difference of the attention probabilities: {diff:.1e}")
    print(
        f"numbers cached for 256 tokens in this block: {cached:,} (full attention: {2 * 256 * cfg.d_model:,})"
    )
    assert diff < 1e-4
    assert cached == 256 * (cfg.kv_latent + cfg.rotary_dim)


if __name__ == "__main__":
    main()
