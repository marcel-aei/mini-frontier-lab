"""Interview exercise 07 (without AI): the arithmetic of a transformer on paper.

A dense decoder-only transformer has d_model 2,048, 24 layers, 16 query heads of dimension 128,
4 key/value heads (grouped-query attention), a SwiGLU MLP with hidden size 5,632, a vocabulary
of 32,000 tokens, and untied embedding and unembedding. Norm weights can be ignored.

1. How many parameters does it have? Which part is the largest?
2. It is trained on 30 billion tokens. How many FLOPs is that, and how many H100-hours at 40
   percent of the 989 TFLOP/s that an H100 does in bf16?
3. Fine-tuning all weights with AdamW in mixed precision: how many bytes per parameter, and how
   much memory before activations? Does it fit on one 80 GB accelerator?
4. How many bytes of KV cache does one token take in bf16? How many requests of 8,192 tokens fit
   on an 80 GB accelerator next to the bf16 weights, keeping a tenth of the memory free?
5. Without grouped-query attention, how many would fit?
6. Doubling the context doubles most activations. Which ones grow faster, and how does
   FlashAttention change that?

Reference solution for comparing afterwards:

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/interview_model_arithmetic.py
"""

from __future__ import annotations

from lab.model.count import kv_cache_bytes, matmul_params, param_count
from lab.model.gpt import GPTConfig
from lab.model.sizing import ACCELERATORS_GIB, GIB

CFG = GPTConfig(
    vocab=32_000,
    d_model=2048,
    n_layers=24,
    n_heads=16,
    n_kv_heads=4,
    d_ff=5632,
    max_seq=8192,
)
H100 = ACCELERATORS_GIB["H100 80GB"] * GIB  # what the driver reports, in bytes


def main() -> None:
    d, layers, kv = 2048, 24, 4 * 128
    attn = 2 * d * d + 2 * d * kv  # q and o full, k and v a quarter
    mlp = 3 * d * 5632
    embed = 2 * 32_000 * d
    n = layers * (attn + mlp) + embed
    print(
        f"1. attention {layers * attn / 1e6:.0f} M, MLP {layers * mlp / 1e6:.0f} M, embeddings {embed / 1e6:.0f} M: {n / 1e9:.2f} B; the MLP is largest"
    )
    assert n == param_count(CFG) - (2 * layers + 1) * d  # norms left out
    assert matmul_params(CFG) == layers * (attn + mlp) + 32_000 * d

    # N counts the weights of matrix multiplications, as in lesson 07.3: the input embedding
    # is a lookup and costs no FLOPs, the unembedding is a matrix multiplication
    n_mm = matmul_params(CFG)
    flops = 6 * n_mm * 30e9
    hours = flops / (0.4 * 989e12) / 3600
    print(
        f"2. 6 N D with N = {n_mm / 1e9:.2f} B weights in matrix multiplications = {flops:.2e} FLOPs; {hours:.0f} H100-hours at 40 percent"
    )
    assert 140 < hours < 150

    full = 16 * n
    print(
        f"3. 2 (bf16 weights) + 2 (grads) + 4 (fp32 master) + 8 (two moments) = 16 bytes: {full / GIB:.1f} GiB, fits in the {H100 / GIB:.1f} GiB of an H100 before activations"
    )
    assert full < H100

    per_token = 2 * layers * 4 * 128 * 2
    per_request = per_token * 8192
    free = H100 * 0.9 - 2 * n
    print(
        f"4. 2 x 24 layers x 4 heads x 128 x 2 bytes = {per_token:,} bytes per token; {per_request / 2**20:.0f} MiB per request; {int(free // per_request)} requests"
    )
    assert per_token * 8192 == kv_cache_bytes(CFG, 1, 8192, bytes_per=2)
    print(
        f"5. with 16 key/value heads, four times the cache: {int(free // (4 * per_request))} requests"
    )

    print(
        "6. the attention pattern, n_heads x seq per token, grows with seq^2 per sequence; "
        "FlashAttention never stores it and recomputes it in the backward pass, so the "
        "activations grow linearly (chapter 11)"
    )


if __name__ == "__main__":
    main()
