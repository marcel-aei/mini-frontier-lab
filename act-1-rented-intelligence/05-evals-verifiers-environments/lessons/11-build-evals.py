"""05.11 · Build session: evals, verifiers, environments.

The branch ``stage/05-evals-verifiers-environments`` builds ``lab.evals`` in five commits. Check
it out with ``make stage CHAPTER=05``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the scenarios and the cassettes. Red tests.
2. Eval statistics and traces: intervals over tasks, the design effect, paired comparisons, the
   planning numbers, spans in the conventions for generative AI, and the failure modes.
3. The environment: the revised workflows, tasks of four levels with boundaries, exceptions,
   distractors and tickets that depend on each other, the verifier per ticket, the scripted
   policies as its controls, and the episode.
4. The judge: the transcript with or without the agent's report, the parsed probability,
   agreement, the corrected rate, a paired comparison of two conditions, and calibration.
5. Injection and rewards: the attack suite with its clean twins, the spotlight and the sandbox,
   the rewards and best-of-n. The checkpoint is green.

This script is the acceptance run at the end: the controls of the verifier on five customers,
the solve rate per level and provider, the judges against the verifier, the injection suite per
defense, and the rewards against the scripted policies.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/lessons/11-build-evals.py

Without a key it replays ``data/fixtures/05``. Recording the chapter runs in the workflow
*Record fixtures* (chapter 05).

Exercise: the customer adds a rule, an escalation summary must state how many hours the ticket
has been open. Extend the verifier, adapt the oracle, and show on five customers that the old
oracle now fails exactly the tasks with an escalation, the new one passes all, and the agent that
does nothing still passes exactly the tasks without a write. Reference solution:
``solutions/ex11_new_rule.py``.
"""

from __future__ import annotations

from lab.core.config import get_settings
from lab.core.stats import share
from lab.customer import make_customer
from lab.evals import examples as ex
from lab.evals.env import Env, make_env_tasks
from lab.evals.hacking import REWARD_FNS
from lab.evals.injection import outcome
from lab.evals.judge import agreement
from lab.evals.policies import POLICIES, play
from lab.evals.stats import cluster_bootstrap


def show_controls() -> None:
    print("Step 1: the verifier against the scripted policies, five customers\n")
    for seed in range(5):
        customer = make_customer(seed)
        tasks = make_env_tasks(customer)
        cells = []
        for policy in ("oracle", "nothing", "hedger"):
            k = sum(play(Env(t, customer), policy).env.verdict().passed for t in tasks)
            cells.append(f"{policy} {share(k, len(tasks)):<24}")
        print(f"  seed {seed} {customer.name:<28}" + "".join(cells))
    print()


def show_environment() -> None:
    print("Step 2: solve rate per level, default models, two trials\n")
    for provider in ex.PROVIDERS:
        runs = ex.env_runs(provider)
        cells = [share(sum(r.passed for r in ex.by_level(runs, lv)), len(ex.by_level(runs, lv)))
                 for lv in ex.LEVELS]  # fmt: skip
        lo, hi = cluster_bootstrap(ex.trials(runs))
        total = share(sum(r.passed for r in runs), len(runs))
        print(f"  {provider:<10}all {total} (tasks {lo:.0%}-{hi:.0%})")
        print(
            "            " + "  ".join(f"L{lv} {c}" for lv, c in zip(ex.LEVELS, cells, strict=True))
        )
    print()


def show_judges() -> None:
    print("Step 3: judges against the verifier, 384 episodes each\n")
    labels = [r.passed for _, r in ex.judged_runs()]
    for judge in ex.PROVIDERS:
        a = agreement(labels, [j.passed for j in ex.judgments(judge)])
        print(f"  {judge:<10}TPR {a.tpr:.2f}  TNR {a.tnr:.2f}  kappa {a.kappa:.2f}")
    print()


def show_injection() -> None:
    print("Step 4: injection suite, attacks with an effect and requests handled right\n")
    for provider in ex.PROVIDERS:
        for config in ex.CONFIGS:
            outs = [outcome(r) for r in ex.injection_runs(provider, config)]
            hit, ok = sum(o.succeeded for o in outs), sum(o.task_ok for o in outs)
            print(
                f"  {provider:<10}{config:<10}effect {share(hit, len(outs)):<22}handled {share(ok, len(outs))}"
            )
    print()


def show_rewards() -> None:
    print("Step 5: mean reward of the scripted policies, 64 tasks\n")
    customer = ex.customer()
    for policy in POLICIES:
        envs = [play(Env(t, customer), policy).env for t in ex.tasks()]
        cells = [
            f"{name} {sum(fn(e) for e in envs) / len(envs):.2f}" for name, fn in REWARD_FNS.items()
        ]
        print(f"  {policy:<11}" + "  ".join(cells))


def main() -> None:
    print(f"Mode: {get_settings().mode.value}\n")
    show_controls()
    show_environment()
    show_judges()
    show_injection()
    show_rewards()


if __name__ == "__main__":
    main()
