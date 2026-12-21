"""Exercise 15.9: the peak without the requests that may wait.

Most of what stood in the gateway when it died were batches, which have until the evening. This
simulates the same morning on one card twice: with everything, and with the batches kept back for
the night's job (lesson 15.5). Chat and tickets alone leave one card most of its time, and nothing
has to be ordered at nine. Sorting the work comes before scaling the fleet.
"""

from __future__ import annotations

from collections import Counter

from lab.core.stats import share
from lab.infer import examples as X
from lab.infer import steptime
from lab.ops import examples as E
from lab.serve import slo, traffic
from lab.serve.examples import OBJECTIVES

if __name__ == "__main__":
    w = E.peak()
    open_then = Counter(x["id"].split("-")[0] for x in w["requests"] if x["status"] == "broken off")
    print("open when the gateway died:", dict(open_then))
    asked = traffic.day(15, w["scale"], (w["start"], w["start"] + w["window"] / 3600))
    now = [r for r in asked if r.cls != "batch"]
    print(f"may wait until the evening: {1 - len(now) / len(asked):.0%} of {len(asked):,} requests")

    chat = E.fixed(1)["reports"]["chat"]
    print("one card, everything (simulated): chat", share(chat["met"], chat["n"]))
    model, engine = X.steptime("bf16", "l40s"), X.gpu("speed-bf16", "l40s")["engine"]
    report = slo.check(steptime.simulate(now, model, engine).done, OBJECTIVES)
    for cls, name in (("chat", "chat"), ("agent", "tickets")):
        r = report[cls]
        print(f"one card, batches kept back (simulated): {name}", share(r.met, r.n))
    assert open_then["batch"] > 0.8 * sum(open_then.values())
    assert all(report[c].share == 1 for c in ("chat", "agent"))
