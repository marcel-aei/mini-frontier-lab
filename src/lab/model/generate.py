"""Generation: one token at a time, with a KV cache, sampling, and log-probabilities.

A model gives a distribution over the next token. Generation picks one, appends it and asks
again. Without a cache every step recomputes all earlier positions; with one, each step computes
only the new token and reads the keys and values of the earlier ones. Sampling decides how the
token is picked; the log-probability of the picked token is what RL (chapter 10) and the router
(chapter 11) need from a model, and what a provider's API returns as ``logprobs``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from lab.model.count import matmul_params
from lab.model.gpt import GPT, GPTConfig


def filter_logits(
    logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0
) -> torch.Tensor:
    """Logits of the distribution that is sampled from: divided by the temperature, then cut to
    the ``top_k`` largest and to the smallest set whose probability reaches ``top_p``."""
    logits = logits / max(temperature, 1e-8)
    if top_k:
        kth = logits.topk(min(top_k, logits.shape[-1]), dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if top_p < 1.0:
        sorted_logits, order = logits.sort(dim=-1, descending=True)
        cum = sorted_logits.softmax(-1).cumsum(-1)
        drop = cum - sorted_logits.softmax(-1) >= top_p  # keep the token that crosses top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, order, sorted_logits)
    return logits


@dataclass
class Generation:
    tokens: list[int]  # the generated tokens, without the prompt
    logprobs: list[float]  # log-probability of each under the model at temperature 1
    flops: int = 0


@torch.no_grad()
def generate(
    model: GPT,
    prompt: list[int],
    new_tokens: int,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    cache: bool = True,
    count_flops: bool = False,
) -> Generation:
    """Continue ``prompt``. Temperature 0 is greedy: always the most likely token."""
    gen = torch.Generator().manual_seed(seed)
    ids = torch.tensor([prompt])
    kv = None
    out = Generation([], [])
    counter = FlopCounterMode(display=False) if count_flops else None
    if counter:
        counter.__enter__()
    try:
        step_input = ids
        for _ in range(new_tokens):
            if cache:
                res = model(step_input, cache=kv)
                kv = res.cache
            else:
                res = model(ids)
            logits = res.logits[0, -1]
            if temperature == 0:
                nxt = int(logits.argmax())
            else:
                probs = filter_logits(logits, temperature, top_k, top_p).softmax(-1)
                nxt = int(torch.multinomial(probs, 1, generator=gen))
            out.tokens.append(nxt)
            out.logprobs.append(F.log_softmax(logits, -1)[nxt].item())
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
            step_input = ids[:, -1:]
    finally:
        if counter:
            counter.__exit__(None, None, None)
            out.flops = counter.get_total_flops()
    return out


@torch.no_grad()
def token_logprobs(model: GPT, ids: list[int]) -> torch.Tensor:
    """Log-probability of each token given the ones before it (the first token has none)."""
    x = torch.tensor([ids])
    logits = model(x).logits[0, :-1]
    return F.log_softmax(logits, -1).gather(1, x[0, 1:, None]).squeeze(1)


def generation_flops(cfg: GPTConfig, prompt: int, new_tokens: int, cache: bool = True) -> int:
    """Forecast of the FLOPs to generate ``new_tokens`` after a prompt of ``prompt`` tokens.

    With a cache the prompt is computed once (prefill), then each new token costs its matrix
    multiplications and attention over the positions so far (decode). Without a cache step t
    recomputes all ``prompt + t`` positions.
    """
    per_token = 2 * matmul_params(cfg)
    attn = 4 * cfg.n_layers * cfg.d_model  # times the positions a query sees
    if cache:
        total = prompt * per_token + attn * prompt * prompt  # prefill: full prompt x prompt
        for t in range(1, new_tokens):  # the first new token comes out of the prefill
            total += per_token + attn * (prompt + t)
        return total
    return sum((prompt + t) * per_token + attn * (prompt + t) ** 2 for t in range(new_tokens))
