"""The lab's GPT computing a step of many sequences against a paged KV cache.

``lab.model.gpt.GPT`` keeps each sequence's keys and values as one tensor that grows by
concatenation, and runs a batch only when all its sequences have the same length. A serving
engine needs neither: the keys and values of every sequence live in one pool of slots, a
sequence's block table says which slots are its own, and one step computes the new tokens of
all sequences together, whatever their lengths, prompts and next tokens mixed.

``PagedGPT`` uses the weights of a ``GPT`` unchanged. A step:

1. puts the new tokens of all sequences into one flat batch, each with its own position, so that
   every matrix multiplication (projections, MLP, unembedding) runs once for all of them;
2. writes each new token's key and value into its slot of the pool;
3. computes attention per sequence over the slots of its block table: the decoding sequences
   (one new token each) together, padded to the longest and masked, in groups whose gathered
   keys and values stay below ``gather_bytes``; each prefill on its own;
4. returns the logits of each sequence's last new token, the only ones that pick a token.

Its outputs equal ``GPT.forward``'s up to rounding (``tests/test_serve.py``), for every
arrangement of blocks in the pool.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F

from lab.model.gpt import GPT, apply_rope


def _quiet(_name: str, x: torch.Tensor) -> torch.Tensor:
    return x


_quiet.quiet = True


class PagedGPT:
    def __init__(self, model: GPT, num_blocks: int, block_size: int, gather_bytes: float = 2**30):
        cfg = model.cfg
        if cfg.pos != "rope" or cfg.kv_latent:
            raise ValueError(
                "PagedGPT supports rotary positions and (grouped) multi-head attention"
            )
        self.model, self.cfg, self.block_size = model.eval(), cfg, block_size
        p = next(model.parameters())
        shape = (cfg.n_layers, num_blocks * block_size, cfg.kv_heads, cfg.d_head)
        self.k = torch.zeros(shape, dtype=p.dtype, device=p.device)
        self.v = torch.zeros_like(self.k)
        self.device = p.device
        self.gather_bytes = gather_bytes  # a layer's gathered keys and values per decode group

    @property
    def bytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()

    def _slots(self, blocks: Sequence[int], start: int, stop: int) -> list[int]:
        bs = self.block_size
        return [blocks[p // bs] * bs + p % bs for p in range(start, stop)]

    def _table(self, block_lists: list[Sequence[int]], lengths: list[int]) -> torch.Tensor:
        """Slots of positions 0 .. length - 1 of each sequence, padded with slot 0: ``(n, width)``,
        computed on the device from the block ids (one entry per block, not per token)."""
        bs = self.block_size
        width = max(lengths)
        nb = -(-width // bs)
        ids = torch.zeros(len(block_lists), nb, dtype=torch.long)
        for r, blocks in enumerate(block_lists):
            k = min(len(blocks), nb)
            ids[r, :k] = torch.tensor(blocks[:k], dtype=torch.long)
        ids = ids.to(self.device)
        slots = (ids[:, :, None] * bs + torch.arange(bs, device=self.device)).reshape(
            len(block_lists), -1
        )
        return slots[:, :width]

    @torch.no_grad()
    def step(self, works: Sequence) -> torch.Tensor:
        """Logits ``(len(works), vocab)`` of the last new token of each ``Work``
        (``lab.serve.scheduler``): its sequence's tokens ``start`` to ``start + n``."""
        cfg, m, dev = self.cfg, self.model, self.device
        ids, pos, new_slots, rows, last = [], [], [], [], []
        for w in works:
            stop = w.start + w.n
            ids += w.seq.tokens[w.start : stop]
            pos += range(w.start, stop)
            new_slots += self._slots(w.seq.blocks, w.start, stop)
            rows.append((len(ids) - w.n, len(ids)))
            last.append(len(ids) - 1)
        n_tok = len(ids)
        ids_t = torch.tensor(ids, device=dev)
        pos_t = torch.tensor(pos, device=dev)
        new_t = torch.tensor(new_slots, device=dev)
        cos, sin = m.rope_cos[pos_t], m.rope_sin[pos_t]  # (tokens, d_head / 2)

        dec = [i for i, w in enumerate(works) if w.n == 1]
        pre = [i for i, w in enumerate(works) if w.n > 1]
        groups = []  # decoding sequences by length, in groups whose padded gather fits
        if dec:
            dec.sort(key=lambda i: works[i].start)
            per_slot = 2 * cfg.kv_heads * cfg.d_head * self.k.element_size()
            group: list[int] = []
            for i in dec:
                width = works[i].start + 1  # the longest so far, since dec is sorted
                if group and (len(group) + 1) * width * per_slot > self.gather_bytes:
                    groups.append(group)
                    group = []
                group.append(i)
            groups.append(group)
        dec_parts = []
        for g in groups:
            lengths = [works[i].start + 1 for i in g]
            table = self._table([works[i].seq.blocks for i in g], lengths)
            mask = torch.arange(max(lengths))[None, :] < torch.tensor(lengths)[:, None]
            rows_g = torch.tensor([rows[i][0] for i in g], device=dev)
            dec_parts.append((table, mask[:, None, None, :].to(dev), rows_g))
        pre_slots = [
            self._table([works[i].seq.blocks], [works[i].start + works[i].n])[0] for i in pre
        ]

        x = m.embed(ids_t)  # (tokens, d_model)
        h_n, kv_n, d_h = cfg.n_heads, cfg.kv_heads, cfg.d_head
        for layer, block in enumerate(m.blocks):
            att = block.attn
            h = block.norm1(x)
            q = att.q(h).view(n_tok, h_n, d_h).transpose(0, 1)  # (heads, tokens, d_head)
            k = att.k(h).view(n_tok, kv_n, d_h).transpose(0, 1)
            v = att.v(h).view(n_tok, kv_n, d_h)
            if cfg.qk_norm:
                q, k = F.rms_norm(q, (d_h,)), F.rms_norm(k, (d_h,))
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            pool_k, pool_v = self.k[layer], self.v[layer]
            pool_k[new_t] = k.transpose(0, 1).to(pool_k.dtype)
            pool_v[new_t] = v.to(pool_v.dtype)
            out = torch.empty(n_tok, h_n, d_h, dtype=q.dtype, device=dev)
            for table, mask, dec_rows in dec_parts:
                qd = q[:, dec_rows].transpose(0, 1)[:, :, None]  # (batch, heads, 1, d_head)
                kd = pool_k[table].transpose(1, 2)  # (batch, kv heads, width, d_head)
                vd = pool_v[table].transpose(1, 2)
                od = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=mask, enable_gqa=True)
                out[dec_rows] = od[:, :, 0]
            for i, slots in zip(pre, pre_slots, strict=True):
                r0, r1 = rows[i]
                n, t = r1 - r0, len(slots)
                qp = q[:, r0:r1][None]  # (1, heads, n, d_head)
                kp = pool_k[slots].transpose(0, 1)[None]
                vp = pool_v[slots].transpose(0, 1)[None]
                causal = torch.ones(n, t, dtype=torch.bool, device=dev).tril(diagonal=t - n)
                op = F.scaled_dot_product_attention(qp, kp, vp, attn_mask=causal, enable_gqa=True)
                out[r0:r1] = op[0].transpose(0, 1)
            x = x + att.o(out.reshape(n_tok, h_n * d_h))
            x = x + block.mlp(block.norm2(x)[None], _quiet)[0]
        logits = m.unembed(m.norm(x[torch.tensor(last, device=dev)]))
        if cfg.softcap:
            logits = cfg.softcap * torch.tanh(logits / cfg.softcap)
        return logits
