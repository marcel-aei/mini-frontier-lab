"""Exercise 12.16: a rule that compares the loss with a reference run.

The rules of ``lab.hardware.monitor`` compare a step with the steps just before it, so a run that
is worse from the start looks normal to them. A reference rule compares the loss, averaged over a
window to remove the step-to-step noise, with a reference run of the same data at the same step,
and fires once the gap exceeds a threshold. Against the run with QK-norm, the run without it at a
learning rate of 0.1 crosses a gap of 0.2 at step 118 of 600, and the rule keeps firing: the run
stalls near a loss of 7 while the reference keeps falling, a gap of about 1 at the end. The
gradient-norm alarm at step 110 fired once and then went quiet. The reference has to be a run on the same data in
the same order: here both stability runs share chapter 09's data and seed.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex16_reference_rule.py
"""

from __future__ import annotations

import json

import numpy as np

from lab.hardware import examples as X

GAP, WINDOW, WARMUP = 0.2, 20, 50


def losses(name: str) -> np.ndarray:
    log = json.loads((X.FIXTURES / "09" / f"{name}.json").read_text())["log"]
    return np.array([r["train_loss"] for r in log if "train_loss" in r])


def first_alarm(run: str, reference: str, gap: float = GAP) -> int | None:
    """The first step after warm-up at which the run's windowed mean loss exceeds the
    reference's by more than ``gap``."""
    a, b = losses(run), losses(reference)
    kernel = np.ones(WINDOW) / WINDOW
    ma, mb = np.convolve(a, kernel, "valid"), np.convolve(b, kernel, "valid")
    for i in range(len(ma)):
        step = i + WINDOW
        if step > WARMUP and ma[i] - mb[i] > gap:
            return step
    return None


if __name__ == "__main__":
    step = first_alarm("stab-plain-0.1", "stab-qk-0.1")
    print(f"no QK-norm, learning rate 0.1: the reference rule fires at step {step}")
    assert step is not None and step < 200
    assert first_alarm("stab-qk-0.1", "stab-qk-0.1") is None
