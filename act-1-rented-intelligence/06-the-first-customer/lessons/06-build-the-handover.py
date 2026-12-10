"""06.6 · Build session: the handover.

The branch ``stage/06-the-first-customer`` builds ``lab.handover`` in five commits. Check it out
with ``make stage CHAPTER=06``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the scenarios, the cassettes and the stores. Red
   tests.
2. The requirement and the rules: the exact bound, the runs a plan needs, its operating
   characteristic, the bounds of a suite; the customer's decisions and the signed workflows,
   which the environment of chapter 05 now accepts in place of its own texts.
3. The tickets and the store: the customer's mix, the handover tasks, the pilot week with its new
   cases; one row per episode, the kept recordings, and the audit that replays them.
4. The gate, the pilot and the flywheel: the sequential decision per workflow, the modes and the
   routing; the team, the comparison with it, and the work list of the flywheel.
5. The report: the go/no-go report and the Terraform variables, generated from the measurements.
   The checkpoint is green.

This script is the acceptance run at the end: the plan, the suite of six models, the decision per
workflow, the pilot, the flywheel and whether the report and the deployment files are current.

    uv run python act-1-rented-intelligence/06-the-first-customer/lessons/06-build-the-handover.py

Without a key it replays ``data/fixtures/06``. Recording the chapter runs in the workflow *Record
fixtures* (chapter 06).

Exercise: the customer adds a fourth workflow, firmware updates, with its own rules. List what
has to exist before its gate can run (tasks, verifier, controls, mix, plan), and change
``lab.handover.traffic`` and ``lab.handover.gate`` so that ``route`` sends its tickets to a person
until then. The reference solution is the test ``test_modes_and_routing`` in
``tests/test_handover.py``: an unknown workflow goes to a person.
"""

from __future__ import annotations

from lab.agent.metrics import always
from lab.core.config import get_settings
from lab.core.stats import share
from lab.handover import examples as ex
from lab.handover.flywheel import items
from lab.handover.gate import Plan
from lab.handover.pilot import tally
from lab.handover.requirement import go_probability, runs_needed


def show_plan() -> None:
    plan = Plan()
    n = runs_needed(plan.target)
    print("Step 1: the plan\n")
    print(
        f"  {n:,} runs without a failure show {plan.target:.1%}; batches of {plan.batch}, Go after {plan.runs:,}"
    )
    print(f"  an agent at the target passes with {go_probability(1 - plan.target, n):.0%}\n")


def show_suite() -> None:
    print("Step 2: the suite, 64 tasks, signed workflows (small: 2 trials, frontier: 1)\n")
    for _, model, size in ex.MODELS:
        runs = ex.suite_runs(model)
        both, tasks = always(ex.trials(runs))
        twice = share(both, tasks) if size == "small" else "-"
        cost = sum(r.cost_usd for r in runs) / len(runs)
        print(
            f"  {size:<9}{model:<22} pass@1 {share(sum(r.passed for r in runs), len(runs)):<22} pass^2 {twice:<22} USD/task {cost:.4f}"
        )
    print()


def show_gate() -> None:
    print("Step 3: the gate per workflow, small models\n")
    for r in ex.gate_results():
        print(
            f"  {r.provider:<10}{r.workflow:<11}{r.decision:<6} {r.runs:>5,} runs, {r.failures} failures, {r.cost_usd:.2f} USD"
        )
    print()


def show_pilot() -> None:
    print("Step 4: the pilot week and the flywheel\n")
    for p in ex.PROVIDERS:
        cs = ex.comparisons(p)
        print(f"  {p:<10}" + ", ".join(f"{k} {v}" for k, v in tally(cs).items()))
        print(f"  {'':<10}flywheel: " + "; ".join(f"{i.case}: {i.action}" for i in items(cs)[:3]))
    print()


def show_report() -> None:
    print("Step 5: the report and the deployment\n")
    print(f"  report for {ex.SMALL[ex.chosen()]}")
    for path, text in ex.deployment_files().items():
        current = path.exists() and path.read_text(encoding="utf-8") == text
        print(f"  {path.relative_to(ex.CHAPTER_DIR)}: {'current' if current else 'out of date'}")


def main() -> None:
    print(f"Mode: {get_settings().mode.value}\n")
    show_plan()
    show_suite()
    show_gate()
    show_pilot()
    show_report()


if __name__ == "__main__":
    main()
