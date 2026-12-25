"""Exercise 14.9: the judge without the features that show a model losing its way.

The prediction that the judge needs them is wrong. Without the share of the steps used, the
repeated writes and the calls per ticket, it accepts about as many results of either model, and
96 percent (bf16) and 98 percent (INT4) of them are right, as before. An agent that goes round in
circles also leaves tickets unhandled or mails unsent, and the remaining features see that.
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
        full, less = accepted(fmt, AFTER), accepted(fmt, fewer)
        print(f"{fmt:9s} all features: {share(*full)} right; without {', '.join(EFFORT)}: "
              f"{share(*less)} right")  # fmt: skip
        assert less[0] / less[1] >= 0.95
