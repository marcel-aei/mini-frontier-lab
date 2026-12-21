"""Exercise 14.3: the hourly price at which the L40S decodes long contexts as cheaply.

At the same batch, the cost of a token is price times step. The two cards cost the same when the
L40S's price is the H100's divided by the step ratio. The ratio is largest for 256 sequences with
long contexts, so this is where the L40S has to be cheapest: below today's price.
"""

from __future__ import annotations

from lab.core.cost import H100_X1, machine_price
from lab.hardware import specs
from lab.infer import examples as X
from lab.infer.gpu import BATCHES, CONTEXTS

if __name__ == "__main__":
    today = machine_price(specs.L40S.machine[0])
    h100, l40s = X.steps("bf16"), X.steps("bf16", "l40s")
    for context in CONTEXTS:
        for b in BATCHES:
            even = machine_price(H100_X1) * h100[b, context] / l40s[b, context]
            verdict = "below" if even < today else "above"
            print(f"context {context:4d}, batch {b:3d}: even at {even:.2f} USD per hour, "
                  f"{verdict} today's {today:.2f}")  # fmt: skip
