"""Exercise 11.7: which feature of the request lowers the router's prediction most?

Fitted on all 128 requests, every weight is negative: in log-odds per standard deviation, the
number of RMAs asked for -1.14, the number of tickets -1.11, the number of visits -1.04, the
number of escalations -0.45. The features are correlated (a request with more tickets asks for
more of everything), so the three large weights share one finding: the customer's model fails
as the batch grows, which is where lesson 10.8 found it failing, and among the actions an
escalation costs it least. Read separately, the weights would overstate how much the router
knows about each kind of action.

    uv run python act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/solutions/ex07_router_weights.py
"""

from __future__ import annotations

from lab.decision import examples as X
from lab.decision.features import BEFORE
from lab.decision.model import DecisionModel


def weights(own: str = "GRPO") -> dict[str, float]:
    t = X.router_table(own)
    return DecisionModel(BEFORE).fit(t.rows, t.own_right).weights()


if __name__ == "__main__":
    w = weights()
    for name, value in sorted(w.items(), key=lambda kv: kv[1]):
        print(f"{name:14s} {value:+.2f}")
    assert all(v < 0 for v in w.values())
    assert min(w, key=w.get) in ("n_rma", "tickets") and max(w, key=w.get) == "n_escalation"
