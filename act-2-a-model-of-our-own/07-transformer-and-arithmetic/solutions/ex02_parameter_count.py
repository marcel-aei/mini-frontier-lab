"""Exercise 07.2: count the parameters of the documents model by hand, part by part.

Embedding, attention, MLP, norms and unembedding of the recorded documents model, each from its
shapes, checked against the model itself. Then: what share of the parameters would sit in the
embedding and the unembedding with a vocabulary of 50,000 tokens instead of 256 bytes?

The exercise asks for both guesses first. The answers: the MLPs hold the most, 62 percent (three
matrices of d times 4d against four of d times d in attention); with 50,000 tokens, embedding and
unembedding would hold 94 percent instead of 8: a small model with a large vocabulary is mostly
lookup table, which is one reason small models tie the two matrices.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex02_parameter_count.py
"""

from __future__ import annotations

from dataclasses import replace

from lab.model import examples as ex
from lab.model.count import param_count


def parts(cfg) -> dict[str, int]:
    d, h = cfg.d_model, cfg.hidden
    return {
        "embedding": cfg.vocab * d,
        "attention": cfg.n_layers * 4 * d * d,
        "MLP": cfg.n_layers * 3 * d * h,
        "norms": (2 * cfg.n_layers + 1) * d,
        "unembedding": d * cfg.vocab,
    }


def main() -> None:
    model = ex.docs_model()[0]
    cfg = model.cfg
    by_hand = parts(cfg)
    for name, n in by_hand.items():
        print(f"{name:<12}{n:>10,}")
    total = sum(by_hand.values())
    print(f"{'total':<12}{total:>10,}  (the model: {model.n_params():,})")
    assert total == model.n_params() == param_count(cfg)
    measured = {
        "embedding": model.embed.weight.numel(),
        "unembedding": model.unembed.weight.numel(),
        "MLP": sum(p.numel() for b in model.blocks for p in b.mlp.parameters()),
    }
    assert all(by_hand[k] == v for k, v in measured.items())

    for vocab in (256, 50_000):
        big = parts(replace(cfg, vocab=vocab))
        share = (big["embedding"] + big["unembedding"]) / sum(big.values())
        print(f"vocabulary {vocab:>6,}: {share:.0%} of the parameters in embedding and unembedding")
    assert share > 0.9  # a small model with a large vocabulary is mostly lookup table


if __name__ == "__main__":
    main()
