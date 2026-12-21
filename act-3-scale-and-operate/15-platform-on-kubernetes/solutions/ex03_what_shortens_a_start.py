"""Exercise 15.3: what each idea takes off the first recorded cold start (a calculation).

A stage that fetches bytes is assumed to scale with them, and two downloads at the same time are
assumed not to slow each other down, which makes the last idea look as good as it can be.
"""

from __future__ import annotations

from lab.ops import coldstart, examples

if __name__ == "__main__":
    start = examples.gpu(examples.BRINGUP)["starts"][0]
    stages = start["stages"]
    began = [e["at"] for e in start["events"] if e["reason"] == "Started"][-1]
    engine = coldstart.engine_phases(began, start["engine_log"])
    saved = {
        "a model of half the size": (stages["weights"] + engine["weights on the GPU"]) / 2,
        "an image of half the size": stages["engine image"] / 2,
        "a compile cache that is kept": engine["first step"],
        "image and weights together": min(stages["weights"], stages["engine image"]),
        "all four": 0.0,
    }
    fetch = max(stages["weights"] / 2, stages["engine image"] / 2)
    rest = stages["engine"] - engine["first step"] - engine["weights on the GPU"] / 2
    left = stages["node"] + stages["node ready"] + fetch + rest + stages["first token"]
    saved["all four"] = start["seconds"] - left
    for idea, s in saved.items():
        print(f"{idea:30s} {s:4.0f} s less, {100 * s / start['seconds']:3.0f}% of the start")
    print(
        f"even then {left:.0f} s remain, {stages['node'] + stages['node ready']:.0f} of them the node"
    )
    assert max(list(saved)[:4], key=saved.get) == "an image of half the size"
    assert saved["a model of half the size"] < 0.05 * start["seconds"]
