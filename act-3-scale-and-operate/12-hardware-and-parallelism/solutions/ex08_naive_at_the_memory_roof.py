"""Exercise 12.8: how fast would naive attention be at the memory roof?

At 4,096 tokens (batch 4, 16 heads of 128) naive attention moves 17.4 GB: the queries, keys,
values and output, and the fp32 score and probability matrices written and read twice. At the
copy's 3.01 TB/s that takes 5.8 ms; it took 21.9. Even a perfect naive implementation would be
7 times slower than the tiled kernel's 0.82 ms. The rest of the gap, a factor of almost 4, is
what the separate kernels add beyond their bytes (the masking, the softmax's own passes over
the rows, and the memory they allocate).

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex08_naive_at_the_memory_roof.py
"""

from __future__ import annotations

from lab.hardware import examples as X

SEQ = 4096


def naive_at_the_roof(seq: int = SEQ) -> dict[str, float]:
    bandwidth = max(r["bytes_per_s"] for r in X.gpu("roofline")["copy"])
    t = {(r["seq"], r["kernel"]): r for r in X.gpu("kernels")["attention"]}
    naive = t[seq, "naive"]
    return {
        "bytes": naive["io_bytes"],
        "at the roof": naive["io_bytes"] / bandwidth,
        "measured": naive["seconds"],
        "tiled": t[seq, "tiled"]["seconds"],
    }


if __name__ == "__main__":
    r = naive_at_the_roof()
    print(f"naive attention at {SEQ} tokens moves {r['bytes'] / 1e9:.1f} GB")
    for key in ("at the roof", "measured", "tiled"):
        print(f"{key:12s} {r[key] * 1e3:6.2f} ms")
    assert r["tiled"] < r["at the roof"] < r["measured"]
