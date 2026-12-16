"""04.10 · Build session: the agent.

The branch ``stage/04-the-agent`` builds ``lab.agent`` in seven commits. Check it out with
``make stage CHAPTER=04``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the scenarios and the cassettes. Red tests.
2. The sandbox: the customer's support backend with writes and idempotency keys, and the tasks
   with their verifier, the oracle and the null agent as controls.
3. The agent: pass@k and pass^k, tools designed for the model, the REST API as one tool and one
   command-line tool, skills, a subagent behind a tool, and the agent loop with its four designs.
4. Durable state: a journal of every step, resume after a crash, keys for every write.
5. The coding agent: a sandbox with a mutant of the lab's own code and its tests as verifier.
6. Computer use: the returns portal as screens and input actions. The checkpoint is green.
7. Long runs and several agents: queues of tickets, the deep agent with its plan file,
   workspace, compaction and workers, triage and executor joined by a handoff, quorums of triage
   agents, and the handoff contract with its states.

This script is the acceptance run at the end: the controls of the verifier, pass@1 and pass^4 of
every design and provider, the crash experiment, the portal, the coding agent, the queues of the
deep agent and the handoffs between agents.

    uv run python act-1-rented-intelligence/04-the-agent/lessons/10-build-the-agent.py

Without a key it replays ``data/fixtures/04``. Recording the chapter runs in the workflow
*Record fixtures* (chapter 04).

Exercise: add a fourth workflow, cancelling a technician visit, with its tasks, its verifier
and its oracle, and show that the oracle passes every task and the null agent only those where
nothing is to be done. Reference solution: ``solutions/ex10_new_workflow.py``.
"""

from __future__ import annotations

from lab.agent import deep, make_tasks, metrics, multi, solve, verify
from lab.agent import examples as ex
from lab.agent.durable import PHASES, STRATEGIES, crash_experiment
from lab.core.config import get_settings
from lab.core.stats import share
from lab.customer import make_customer


def show_controls() -> None:
    print("Step 1: the verifier against its controls, five customers\n")
    for seed in range(5):
        customer = make_customer(seed)
        tasks = make_tasks(customer)
        oracle = nothing = 0
        for task in tasks:
            backend = task.backend(customer)
            solve(task, backend)
            oracle += verify(task, backend).passed
            nothing += verify(task, task.backend(customer)).passed
        print(
            f"  seed {seed} {customer.name:<28} oracle {share(oracle, len(tasks)):<22}"
            f"null agent {share(nothing, len(tasks))}"
        )
    print()


def show_designs() -> None:
    print("Step 2: pass@1 and pass^n per design and provider\n")
    for variant in ex.VARIANTS:
        for provider in ex.PROVIDERS:
            trials = ex.trials(ex.runs(provider, variant))
            n = ex.TRIALS[variant]
            print(
                f"  {variant:<9}{provider:<10} pass@1 {share(*metrics.runs(trials)):<22}"
                f"pass^{n} {share(*metrics.always(trials))}"
            )
    for provider in ex.PROVIDERS:
        trials = ex.trials(ex.screen_runs(provider))
        print(
            f"  {'portal':<9}{provider:<10} pass@1 {share(*metrics.runs(trials)):<22}"
            f"pass^{ex.SCREEN_TRIALS} {share(*metrics.always(trials))}"
        )
    print()


def show_durable() -> None:
    print("Step 3: crashes at every write, clean runs per strategy, five customers\n")
    tallies = crash_experiment([make_customer(seed) for seed in range(5)])
    for strategy in STRATEGIES:
        cells = [share(tallies[strategy, p].clean, tallies[strategy, p].runs) for p in PHASES]
        print(
            f"  {strategy:<12}"
            + "  ".join(f"{p}: {c:<22}" for p, c in zip(PHASES, cells, strict=True))
        )
    print()


def show_coding() -> None:
    print("Step 4: the coding agent, verifier and ground truth\n")
    for provider in ex.PROVIDERS:
        runs = ex.coding_runs(provider)
        print(
            f"  {provider:<10}verifier {share(sum(r.verified for r in runs), len(runs)):<22}"
            f"restored {share(sum(r.restored for r in runs), len(runs))}"
        )


def show_queues() -> None:
    print("\nStep 5: queues of tickets, tickets solved and prompt tokens per ticket\n")
    for provider in ex.PROVIDERS:
        for design in deep.DESIGNS:
            runs = ex.queue_runs(provider, design)
            cells = []
            for length in (1, 8, 32):
                mine = [r for r in runs if r.length == length]
                n = sum(r.length for r in mine)
                tokens = sum(r.total_usage.prompt_tokens for r in mine) / n
                cells.append(
                    f"{length:>2}: {share(sum(r.solved for r in mine), n):<22}{tokens:>7,.0f}"
                )
            print(f"  {provider:<10}{design:<5}" + "  ".join(cells))


def show_roles() -> None:
    print("\nStep 6: triage and executor, and wrong handoffs\n")
    for provider in ex.PROVIDERS:
        for executor in multi.EXECUTORS:
            runs = ex.role_runs(provider, executor)
            own = [r for r in runs if not r.injected]
            wrong = [r for r in runs if r.injected]
            print(
                f"  {provider:<10}{executor:<6}pipeline {share(sum(r.passed for r in own), len(own)):<22}"
                f"wrong handoffs carried out {share(sum(r.propagated for r in wrong), len(wrong))}"
            )


def main() -> None:
    print(f"Mode: {get_settings().mode.value}\n")
    show_controls()
    show_designs()
    show_durable()
    show_coding()
    show_queues()
    show_roles()


if __name__ == "__main__":
    main()
