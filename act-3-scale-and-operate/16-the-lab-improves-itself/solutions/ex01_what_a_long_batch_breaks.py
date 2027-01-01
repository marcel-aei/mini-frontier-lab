"""Exercise 16.1: which workflow suffers most when the batch grows.

Technician visits. A return or an escalation can be decided from its own ticket; a visit takes the
earliest slot that is still free, so it also depends on the visits booked before it. A program that
hands over one ticket at a time has to keep that order and the same calendar.
"""

from __future__ import annotations

import numpy as np

from lab.evals.stats import cluster_bootstrap
from lab.improve import examples as I

if __name__ == "__main__":
    loss = {}
    for kind in ("rma", "escalation", "visit"):
        line, shares = [], {}
        for n in I.SIZES:
            per_batch: dict[str, list[bool]] = {}
            for t in I.tickets():
                if t["kind"] == kind and t["size"] == n:
                    per_batch.setdefault(t["task"], []).append(t["mode"] == "ok")
            shares[n] = float(np.mean(sum(per_batch.values(), [])))
            lo, hi = cluster_bootstrap(per_batch)
            line.append(f"{n} tickets {shares[n]:.0%} ({lo:.0%} to {hi:.0%})")
        loss[kind] = shares[3] - shares[10]
        print(f"{kind:10s} " + ", ".join(line) + f"; loss {100 * loss[kind]:.0f} points")
    assert max(loss, key=loss.get) == "visit"
    assert loss["visit"] > 1.5 * max(loss["rma"], loss["escalation"])
