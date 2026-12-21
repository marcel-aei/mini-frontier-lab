"""Exercise 14.9: the judge without the features that show a model losing its way.

The prediction that the judge needs them is wrong. Without the share of the steps used, the
repeated writes and the calls per ticket, it accepts about as many results of either model, and
96 percent (bf16) and 98 percent (INT4) of them are right, as before.

The reason is not that it sees a lost model by other signs. A judge that knows only the number of
tickets accepts exactly the 512 single tickets and is right as often. What this judge has learned
is above all that single tickets go well and batches do not. That keeps its target, and it is a
warning: a target can be met without the judge having looked at the work.
"""

from __future__ import annotations

import numpy as np

from lab.core.stats import share
from lab.decision.bands import ACCEPT, nested_apply
from lab.decision.features import AFTER
from lab.infer import examples as X

EFFORT = ("step_share", "repeats", "calls_per_ticket")


def accepted(fmt: str, names: tuple[str, ...]) -> tuple[int, int]:
    """(right, all) of the results the judge accepts, fitted on the first bf16 evaluation."""
    _, right, tasks, traces = X.judged("bf16", X.FIRST_EVAL)
    _, y, t, rows = X.judged(fmt)
    with np.errstate(over="ignore"):
        _, band = nested_apply(traces, right, tasks, rows, t, names,
                               max_error=0.05, max_escalated_pass=0.2)  # fmt: skip
    ok = band == ACCEPT
    return int(y[ok].sum()), int(ok.sum())


if __name__ == "__main__":
    fewer = tuple(n for n in AFTER if n not in EFFORT)
    for fmt in ("bf16", "int4-gptq"):
        full, less, size = (accepted(fmt, names) for names in (AFTER, fewer, ("tickets",)))
        print(f"{fmt:9s} all features: {share(*full)} right; without {', '.join(EFFORT)}: "
              f"{share(*less)} right; with the number of tickets alone: {share(*size)} right")  # fmt: skip
        assert less[0] / less[1] >= 0.95 and size[0] / size[1] >= 0.95 and size[1] == 512
