"""Exercise 13.5: in the static run, what share of the places in its batches were empty?

A static batch starts with a step in which every sequence is prefilling; its size is the number
of sequences in that step. In every later step of the batch, the places of the sequences that
have finished stay empty. Summed over all steps, the empty places against the places the batches
started with give the share of the batch the static engine wasted while it waited for the
longest request of each batch.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex05_empty_places.py
"""

from __future__ import annotations

from lab.serve import examples as X


def empty_share(load: str = "x8-static") -> tuple[int, float]:
    """(batches, share of places empty over all steps)."""
    steps = X.load(load)[1].steps
    size, places, used, batches = 0, 0, 0, 0
    for s in steps:
        if s.shape.prefill_seqs == s.running:  # every sequence prefills: a new batch
            size, batches = s.running, batches + 1
        places += size
        used += s.running
    return batches, 1 - used / places


if __name__ == "__main__":
    batches, empty = empty_share()
    print(f"{batches:,} static batches; {empty:.0%} of their places were empty, step by step")
    assert 0 < empty < 1
