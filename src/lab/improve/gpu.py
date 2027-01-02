"""Chapter 16's GPU runs: what the workflow *Train on GPU* can start (``PLANS``) and what each
measures. Nothing here starts a machine; ``scripts/improve_gpu.py`` runs on it.

``si-probe``, on one H100: the customer's model on 150 development batches, handed over whole, one
ticket after the other, and one after the other with a journal (``episodes.Variant``); then the
better form of the two on the 64 requests of chapter 05, where the earlier numbers come from.

``si-search``, on one H100: the same engine answers orders from the run's folder in the store
(``lab.improve.mailbox``) until it is told to end. ``scripts/improve_search.py`` writes them.

``si-learn``, on one H100: the model with a tool that compares the numbers itself, as the cheap
alternative; then GRPO on the tickets the model gets wrong (``lab.improve.learn``), and the trained
model on the same batches: ticket by ticket, with that tool, and with whole lists, which it was not
trained on.
"""

from __future__ import annotations

from lab.core.cost import H100_X1
from lab.improve.episodes import CHECKS, JOURNAL, RECORD, SPLIT, WHOLE, Variant
from lab.pretrain.gpu import Plan

PLANS = {
    "si-probe": Plan("si-probe", H100_X1, 1.5,
                     "the customer's model on batches handed over whole and ticket by ticket"),
    "si-search": Plan("si-search", H100_X1, 3.5,
                      "the customer's model answers the orders of a search for better instructions"),
    "si-learn": Plan("si-learn", H100_X1, 4.2,
                     "GRPO on the tickets that still fail, against a tool that compares the numbers"),
}  # fmt: skip

TRIALS = 8
SUITE_TRIALS = 32  # as chapter 14 measured the suite
PROBE: dict[str, Variant] = {f"probe-{v.name}": v for v in (WHOLE, SPLIT, JOURNAL)}
SUITE: dict[str, Variant] = {"suite-journal": JOURNAL}

BEFORE: dict[str, Variant] = {"probe-checks": CHECKS}
LEARNED: dict[str, Variant] = {f"learned-{v.name}": v for v in (RECORD, CHECKS, WHOLE)}
VARIANTS = PROBE | SUITE | BEFORE | LEARNED
AFTER = 900  # seconds kept for each evaluation of the trained model


def parts(plan: str = "si-probe") -> list[str]:
    """The parts in the order they run, what the decision needs first."""
    if plan == "si-search":
        return ["environment", "checkpoint", "serve"]
    if plan == "si-learn":
        return ["environment", "checkpoint", *BEFORE, "learn", *LEARNED]
    return ["environment", "checkpoint", *PROBE, *SUITE]


def part_seconds(part: str) -> float:
    """The time after which a part counts as hung. Chapter 14's evaluation of 2,048 episodes took
    590 seconds with the engine's start."""
    if part == "serve":
        return 4 * 3600  # it ends itself: told to, left alone, or at the run's time limit
    if part == "learn":
        return 3 * 3600
    return 2400 if part.startswith(("probe", "suite", "learned")) else 1200
