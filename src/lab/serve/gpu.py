"""Chapter 13's GPU run: what the workflow *Train on GPU* can start (``PLANS``), and the engine it
measures. Nothing here starts a machine; ``scripts/serving_gpu.py`` runs on it.

``sv-bench``, one H100:

* ``engine-steps``: the engine's step at a grid of shapes (``lab.serve.bench``), with chapter
  09's model, the lab's own GPT of 436 million parameters, as the engine's model;
* ``engine-load``: the engine serving windows of the customer's traffic (``lab.serve.traffic``)
  at several scales and settings, every request's times and every step recorded;
* ``qwen-steps``: prefill and decode steps of the customer's model, Qwen3.5-2B, through
  Hugging Face's implementation, and the memory its cache takes per sequence.

The engine runs the lab's GPT because the engine is written for it: ``PagedGPT`` computes the
GPT's attention against the paged pool. The customer's model mixes full attention with linear
attention, whose state per sequence a paged pool does not hold; its step times come from its
reference implementation, and the simulator carries them over (lessons 13.14 and 13.15).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from lab.pretrain.gpu import Plan

PLANS = {
    "sv-bench": Plan("sv-bench", "g2-standard-8", 1.0,
                     "the engine's steps and loads, and the customer's model's steps, on one GPU",
                     elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),)),
}  # fmt: skip

CUSTOMER_MODEL = "Qwen/Qwen3.5-2B"
MAX_SEQ = 16_384  # longer than every recorded conversation (lab.serve.traffic)
BLOCK_SIZE = 16
# the windows of traffic the engine serves: (name, scale, settings); the clock starts at 09:00
WINDOW = (9.0, 9.0 + 10 / 60)  # ten minutes of the morning peak
LOADS = (
    ("x1", 1, {}),
    ("x8", 8, {}),
    ("x8-no-prefix", 8, {"share": False}),
    ("x8-static", 8, {"policy": "static", "max_seqs": 64}),
    ("x32", 32, {}),  # last: the longest, and the one a time limit may cut
)
SETTINGS = {"policy": "continuous", "max_seqs": 256, "max_tokens": 8192, "share": True}
LOAD_SEED = 13  # the draw of the traffic the engine serves; the simulator replays the same one


def load_requests(scale: float, vocab: int, window: tuple[float, float] = WINDOW):
    """The requests of one load the engine serves (``LOADS``), in the engine's vocabulary."""
    from lab.serve import traffic

    return remap(traffic.day(seed=LOAD_SEED, scale=scale, hours=window), vocab)


def engine_model(device: str = "cpu", dtype=None, tiny: bool = False):
    """The engine's model: chapter 09's published main run, its rotary tables extended to
    ``MAX_SEQ`` (the weights do not depend on the length; past 2,048 tokens its predictions
    degrade, its step times do not). ``tiny``: a random small GPT for a CPU."""
    import torch

    from lab.model.gpt import GPT, GPTConfig
    from lab.pretrain.gpu import load_published

    if tiny:
        torch.manual_seed(0)
        cfg = GPTConfig(vocab=512, d_model=64, n_layers=2, n_heads=4, max_seq=MAX_SEQ,
                        qk_norm=True, softcap=15.0)  # fmt: skip
        return GPT(cfg).eval().to(device)
    published, _ = load_published()
    model = GPT(replace(published.cfg, max_seq=MAX_SEQ))
    model.load_state_dict(published.state_dict())
    return model.eval().to(device=device, dtype=dtype or torch.bfloat16)


def remap(requests, vocab: int):
    """The requests with every token id taken modulo ``vocab``: the engine's model has a smaller
    vocabulary than the tokenizer that wrote them. Equal tokens stay equal, so every prefix that
    two requests share stays shared."""
    out = []
    for r in requests:
        reply = None if r.reply is None else np.asarray(r.reply) % vocab
        out.append(replace(r, prompt=np.asarray(r.prompt) % vocab, reply=reply))
    return out
