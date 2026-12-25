"""Exercise 15.5: two GPUs, a faster engine, or a node that goes at once.

A calculation from the three measured parts of a night. Two GPUs halve the work and double the
start and the empty node, so the night is over sooner and costs more. An engine twice as fast saves
half of the work. Removing the node at once saves nearly the whole last part, needs no new model
and no new engine, and is the largest saving of the three.
"""

from __future__ import annotations

import numpy as np

from lab.core import cost
from lab.ops import examples

if __name__ == "__main__":
    price = cost.machine_price(examples.gpu(examples.NIGHT)["gpu_machine"])
    start, work, empty = (
        float(np.mean([n[part] for n in examples.nights()])) for part in ("start", "work", "empty")
    )
    ways = {  # paid GPU seconds, seconds until the last batch is answered
        "as measured": (start + work + empty, start + work),
        "two GPUs": (2 * (start + work / 2 + empty), start + work / 2),
        "engine twice as fast": (start + work / 2 + empty, start + work / 2),
        "node removed at once": (start + work, start + work),
    }
    usd = {name: paid / 3600 * price for name, (paid, _) in ways.items()}
    for name, (_, over) in ways.items():
        print(f"{name:21s} {usd[name]:.2f} USD, answered after {over / 60:4.1f} minutes "
              f"({usd[name] / usd['as measured'] - 1:+.0%})")  # fmt: skip
    assert usd["two GPUs"] > 1.5 * usd["as measured"]
    assert min(usd, key=usd.get) == "node removed at once"
    # no engine, however fast, gets below the start and the empty node
    print(f"an engine that needs no time: {(start + empty) / 3600 * price:.2f} USD")
    assert usd["node removed at once"] < 1.1 * (start + empty) / 3600 * price
