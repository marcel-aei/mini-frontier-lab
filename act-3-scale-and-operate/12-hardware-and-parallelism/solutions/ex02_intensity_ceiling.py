"""Exercise 12.2: does a decode step of the customer's model ever become compute-bound?

No, at no batch size. A larger batch shares the weights' 3.76 GB among more sequences, but every
sequence brings its own bytes: its keys and values (12,288 bytes per cached token in the six
full-attention layers) and the fp32 state of the 18 Gated DeltaNet layers (19.8 MB, read and
written every step). As the batch grows, the FLOPs per byte approach those per-sequence bytes'
ratio, a ceiling: about 95 FLOPs per byte with an empty cache, 44 at 4,096 tokens and 12 at 32,768,
all below the H100's ridge point of 295. Longer contexts lower the ceiling. A calculation; lesson
12.4 measures the step times.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex02_intensity_ceiling.py
"""

from __future__ import annotations

from lab.hardware import roofline as R
from lab.hardware import specs as S

BATCHES = (1, 8, 64, 512, 4096)
CONTEXTS = (0, 512, 4096, 32768)


def ceiling(context: int) -> float:
    """FLOPs per byte of one more sequence: the limit as the batch grows."""
    q = R.qwen35_2b()
    per_seq_flops = 2 * q.matmul_params + context * q.attn_flops_per_position
    per_seq_bytes = context * q.kv_bytes_per_token + 2 * q.state_bytes
    return per_seq_flops / per_seq_bytes


def intensities() -> dict[int, list[float]]:
    h100, q = S.ACCELERATORS["H100 80GB"], R.qwen35_2b()
    return {c: [R.decode_step(h100, q, b, c).intensity for b in BATCHES] for c in CONTEXTS}


if __name__ == "__main__":
    ridge = S.ACCELERATORS["H100 80GB"].ridge()
    for c, xs in intensities().items():
        print(
            f"context {c:6d}: "
            + " ".join(f"{x:5.1f}" for x in xs)
            + f"   ceiling {ceiling(c):5.1f}"
        )
        assert max(xs) < ceiling(c) < ridge
    print(f"H100 ridge point: {ridge:.0f} FLOPs per byte")
