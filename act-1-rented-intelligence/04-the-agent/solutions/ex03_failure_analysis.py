"""Solution to exercise 04.3: which failures the designed tools prevent, and which remain.

Every failed run is classified by its workflow, its case (does the workflow demand the action or
forbid it) and the verifier's reason. Three groups:

* **Prevented by construction**: a second RMA for the same ticket. The designed ``create_rma``
  refuses it, so it cannot appear with the designed tools whatever the model does.
* **Made less likely**: decisions that need a number the designed tools compute and the raw API
  leaves to the model: days since delivery (returns), hours a ticket is open (escalations), free
  slots within the response time (visits). With the designed tools the model can still misread
  the number; it no longer has to calculate it.
* **Remaining**: a wrong decision on numbers that were stated correctly. The designed
  ``list_free_slots`` returns the free slots within the response time, earliest first; booking
  another one is a decision of the model. The same holds for every failure of a design that
  gives the numbers the designed tools give, such as the command-line tool, whose commands return
  what the designed tools return as plain text.

The three designs are compared on the same 24 tasks with two trials each.

In the recorded runs the designed tools never fail, and all 7 failures of the raw API fall into the
second group. The 3 failures of the command-line tool (all Gemini) fall into the third: an RMA
past the return window and escalations before the limit, with the days and hours stated in the
results. No run tried a second RMA, so the guard of the first group was never needed: a guard is
insurance against a failure that this eval did not provoke, not a measured gain.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex03_failure_analysis.py
"""

from __future__ import annotations

from collections import Counter

from lab.agent import examples as ex


def duplicate_rmas(run) -> int:
    calls = [a for name, a in run.tool_trace if name == "api" and a.get("path") == "/rmas"]
    return max(0, len(calls) - 1) if run.verdict.reason == "duplicate" else 0


def group(run, numbers_stated: bool) -> str:
    """``numbers_stated``: the design returns days, hours and the slots in time, as computed."""
    if run.verdict.reason == "duplicate":
        return "prevented by construction"
    if run.verdict.reason == "wrong" or numbers_stated:
        return "remaining"
    return "made less likely"


def main() -> None:
    designs = {
        "designed tools": [
            r for p in ex.PROVIDERS for r in ex.runs(p, "skills")[: 2 * len(ex.tasks())]
        ],
        "REST API": [r for p in ex.PROVIDERS for r in ex.runs(p, "raw")],
        "command-line tool": [r for p in ex.PROVIDERS for r in ex.runs(p, "shell")],
    }
    for label, runs in designs.items():
        failed = [r for r in runs if not r.passed]
        print(f"{label}: {len(failed)} of {len(runs)} runs failed")
        by = Counter((r.task.kind, r.task.case, r.verdict.reason) for r in failed)
        for (kind, case, reason), n in sorted(by.items()):
            print(f"  {kind:<11}{case:<10}{reason:<10}{n}")
        groups = Counter(group(r, label != "REST API") for r in failed)
        print("  " + ", ".join(f"{g}: {n}" for g, n in sorted(groups.items())))
        print()
    designed = designs["designed tools"]
    # The guard holds: with the designed tools no ticket ever got two RMAs.
    assert not any(r.verdict.reason == "duplicate" and r.task.kind == "rma" for r in designed)
    tried = sum(1 for r in designed if [n for n, _ in r.tool_trace].count("create_rma") > 1)
    print(f"designed tools: {tried} runs tried a second RMA and were refused by create_rma")
    raw_dupes = sum(duplicate_rmas(r) for r in designs["REST API"])
    print(f"REST API: {raw_dupes} repeated RMAs reached the backend")


if __name__ == "__main__":
    main()
