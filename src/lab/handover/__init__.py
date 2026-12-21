"""The handover: from an eval to a go/no-go that a customer signs.

>>> from lab.handover import runs_needed, upper_bound
>>> runs_needed(0.999)  # runs without a failure that show 99.9 percent with 95 percent confidence
2995
"""

from lab.handover.flywheel import Item, items, new_cases
from lab.handover.gate import (
    BATCH,
    GateResult,
    Plan,
    assist_value,
    automated_share,
    decide,
    gate_result,
    modes,
    route,
)
from lab.handover.pilot import TEAM_ERROR, Comparison, agent_errors, compare, tally, team_writes
from lab.handover.report import agent_env, report
from lab.handover.requirement import (
    TARGET,
    expected_runs,
    go_probability,
    runs_needed,
    suite_bounds,
    true_rate_for,
    upper_bound,
)
from lab.handover.rules import DECISIONS, Decision, decisions, rules
from lab.handover.store import Store, audit, row
from lab.handover.traffic import (
    MIX,
    NEW_CASES,
    SHARE,
    WORKFLOWS,
    handover_task,
    make_case,
    pilot_tasks,
)

__all__ = [
    "BATCH",
    "DECISIONS",
    "MIX",
    "NEW_CASES",
    "SHARE",
    "TARGET",
    "TEAM_ERROR",
    "WORKFLOWS",
    "Comparison",
    "Decision",
    "GateResult",
    "Item",
    "Plan",
    "Store",
    "agent_env",
    "agent_errors",
    "assist_value",
    "audit",
    "automated_share",
    "compare",
    "decide",
    "decisions",
    "expected_runs",
    "gate_result",
    "go_probability",
    "handover_task",
    "items",
    "make_case",
    "modes",
    "new_cases",
    "pilot_tasks",
    "report",
    "route",
    "row",
    "rules",
    "runs_needed",
    "suite_bounds",
    "tally",
    "team_writes",
    "true_rate_for",
    "upper_bound",
]
