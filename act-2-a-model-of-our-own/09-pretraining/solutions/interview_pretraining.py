"""Interview exercise 09 (without AI): reference solution, for comparing afterwards.

1. A model of 560 million parameters (the matrices that multiply a token) trains on 10.5 tokens
   per parameter. How many tokens and FLOPs is that (6 per parameter and token), how long does
   it take on eight H100 at 989 TFLOP/s each and 40 percent utilization, and what does it cost
   at 67.50 USD per hour for the machine?
2. One Newton-Schulz step of Muon with the coefficients (3.4445, -4.7750, 2.0315) on the
   matrix diag(1, 0.1): what are the two singular values after the step, and by how much did
   the ratio between them shrink?
3. A layer with 64 experts of width 1,024 at model width 2,048 (SwiGLU, three matrices each),
   8 experts per token: parameters in the layer, parameters a token passes through, and the
   share of the experts' weights that does work for one token.
4. Cache per token for one layer in bfloat16: 32 heads of 128 with multi-head attention, with
   8 key-value heads, and with latent attention of width 512 plus a rotary key of 64. For 60
   layers and a context of 32,768 tokens, how many GiB per sequence each?
5. Three runs of 2,500, 5,000 and 10,000 steps: with cosine schedules each is a run of its own.
   With WSD and a decay over the last 20 percent, from which steps do the two short runs branch
   off the long one, and how many steps do all three cost together in each case?
"""

from __future__ import annotations

# 1. Chinchilla-style arithmetic
n = 560e6
d = 10.5 * n
c = 6 * n * d
seconds = c / (8 * 989e12 * 0.40)
hours = seconds / 3600
usd = hours * 67.50
print(f"1. {d / 1e9:.2f} B tokens, {c:.2e} FLOPs, {hours:.2f} h, {usd:.0f} USD")
assert round(d / 1e9, 2) == 5.88 and abs(c - 1.98e19) < 0.01e19
assert round(hours, 2) == 1.73 and round(usd) == 117

# 2. one Newton-Schulz step: normalize by the Frobenius norm, then a s + b s^3 + c s^5
a, b, cc = 3.4445, -4.7750, 2.0315
norm = (1 + 0.1**2) ** 0.5
s = [1 / norm, 0.1 / norm]
after = [a * x + b * x**3 + cc * x**5 for x in s]
print(
    f"2. singular values {after[0]:.3f} and {after[1]:.3f}: ratio {s[0] / s[1]:.1f} -> {after[0] / after[1]:.1f}"
)
assert abs(after[0] - 0.705) < 0.01 and abs(after[1] - 0.338) < 0.01
assert round(after[0] / after[1], 1) == 2.1

# 3. a mixture of experts
per_expert = 3 * 2048 * 1024
total, active = 64 * per_expert, 8 * per_expert
print(f"3. {total / 1e6:.1f} M per layer, {active / 1e6:.1f} M per token ({active / total:.1%})")
assert round(total / 1e6, 1) == 402.7 and round(active / 1e6, 1) == 50.3 and active / total == 0.125

# 4. the cache per token and layer, in bytes (bfloat16 = 2 bytes)
mha = 2 * 32 * 128 * 2
gqa = 2 * 8 * 128 * 2
mla = (512 + 64) * 2
gib = {k: v * 60 * 32_768 / 2**30 for k, v in {"MHA": mha, "GQA": gqa, "MLA": mla}.items()}
print(
    f"4. per token and layer {mha:,} / {gqa:,} / {mla:,} bytes;",
    ", ".join(f"{k} {v:.1f} GiB" for k, v in gib.items()),
)
assert (mha, gqa, mla) == (16_384, 4_096, 1_152)
assert round(gib["MHA"], 1) == 30.0 and round(gib["GQA"], 1) == 7.5 and round(gib["MLA"], 2) == 2.11

# 5. WSD branches: a short run is the long run's flat part up to 80 percent of its own length
lengths = (2_500, 5_000, 10_000)
branch_at = [round(0.8 * n) for n in lengths[:-1]]
cosine_steps = sum(lengths)
wsd_steps = lengths[-1] + sum(n - at for n, at in zip(lengths[:-1], branch_at, strict=True))
print(f"5. branch at steps {branch_at}; cosine {cosine_steps:,} steps, WSD {wsd_steps:,}")
assert branch_at == [2_000, 4_000] and cosine_steps == 17_500 and wsd_steps == 11_500
