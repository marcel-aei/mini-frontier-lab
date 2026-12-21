"""Exercise 14.2: what recorded graphs save when 256 sequences decode together.

Predict first. The graphs save launches, and a step launches the same kernels for one sequence as
for 256. While a kernel runs, the next one is already being launched, so a launch costs time only
if it takes longer than the kernel before it.

On the H100 that holds at every batch: the kernels of 256 sequences take 10 ms, the launches 14.
The saving stays at 12.6 ms and only the factor shrinks, from 6.9 to about 2. On the L40S the
kernels of 256 long sequences take 42 ms. They hide the launches, and the graphs save nothing.
"""

from __future__ import annotations

from lab.infer import examples as X
from lab.infer.gpu import BATCHES, CONTEXTS

if __name__ == "__main__":
    for card in ("h100", "l40s"):
        eager, graphs = X.steps("bf16-eager", card), X.steps("bf16", card)
        for context in CONTEXTS:
            for b in BATCHES:
                e, g = eager[b, context], graphs[b, context]
                print(f"{card}, context {context:4d}, batch {b:3d}: {e * 1000:5.1f} and "
                      f"{g * 1000:5.1f} ms, saved {(e - g) * 1000:5.1f} ms, {e / g:4.1f}x")  # fmt: skip
