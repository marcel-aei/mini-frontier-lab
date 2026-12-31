"""Exercise 15.7: a gateway that recognizes a conversation by the beginning of its prompt.

The key is the first 2,048 tokens. While a prompt is shorter than that, every turn adds to it, so
every turn has a new key and lands anywhere: with two replicas, on the same one half of the time.
Only when the prompt is longer does the key stand still. Nothing fails and no error is logged; the
only trace is a cached share a little below what one replica reaches.
"""

from __future__ import annotations

from lab.core.stats import share
from lab.ops import examples
from lab.ops.pod.gateway import PREFIX, prefix_of

if __name__ == "__main__":
    windows = [w for x in (32, 64) for w in examples.routed(x, "prefix", examples.ROUTES_BY_PREFIX)]
    turns = [t for w in windows for t in examples.turns(w)]
    kept = {}
    for name, rows in (("shorter", [t for t in turns if t["before"] < PREFIX]),
                       ("longer", [t for t in turns if t["before"] >= PREFIX])):  # fmt: skip
        same = sum(t["same"] for t in rows)
        kept[name] = same / len(rows)
        print(f"earlier prompt {name} than {PREFIX:,} tokens: {share(same, len(rows))} stayed")

    # the cause, without a cluster: a key that changes while the prompt grows
    prompt = list(range(5000))
    for a, b in ((1000, 1300), (3000, 3300)):
        moved = prefix_of(prompt[:a]) != prefix_of(prompt[:b])
        print(f"from {a:,} to {b:,} tokens the key {'changes' if moved else 'stays'}")

    turns = [t for w in windows if w["scale"] == 64 for t in examples.turns(w)]
    whole = sum(t["cached"] for t in turns) / sum(t["prompt"] for t in turns)
    named = [t for w in examples.routed(64, "conversation") for t in examples.turns(w)]
    after = sum(t["cached"] for t in named) / sum(t["prompt"] for t in named)
    print(
        f"cached at 64 times the load: with the prompt as key {whole:.1%}, with the conversation's name {after:.1%}"
    )
    assert 0.45 < kept["shorter"] < 0.55 < 0.9 < kept["longer"]
    assert whole < after
