"""Exercise 14.15: the link over which moving a cache takes as long as one token may take.

A 1,000-token cache is 32 MB, so 50 ms allow 0.64 GB per second, about 5 Gbit/s. Any network
between two machines of a cluster is faster. Most of the 32 MB is the fixed state, 19.8 MB: this
hybrid model carries it for every sequence, however short, and only 12.3 kB for each token. A model
with a full cache per token would move far more after a long prompt and far less after a short one
(a calculation).
"""

from __future__ import annotations

from lab.infer.disagg import KV_BYTES_PER_TOKEN, LINK, STATE_BYTES, cache_seconds

ACCEPTED = 0.05  # seconds per token, the chat's objective (lesson 13.2)

if __name__ == "__main__":
    size = STATE_BYTES + 1000 * KV_BYTES_PER_TOKEN
    slowest = size / ACCEPTED
    print(f"{size / 1e6:.1f} MB, of which {STATE_BYTES / size:.0%} the fixed state")
    print(f"50 ms over {slowest / 1e9:.2f} GB/s ({slowest * 8 / 1e9:.1f} Gbit/s); "
          f"over 100 Gbit/s {cache_seconds(1000) * 1000:.1f} ms")  # fmt: skip
    assert slowest < LINK and size / 2 < STATE_BYTES
