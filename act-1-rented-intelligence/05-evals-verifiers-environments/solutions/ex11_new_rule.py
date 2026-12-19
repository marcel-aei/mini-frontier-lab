"""Exercise 05.11: a new rule, its verifier and its controls.

The customer adds a rule: an escalation summary must state how many hours the ticket has been
open. The verifier gets one more check, the oracle one more detail, and the controls are run
again on five customers: the old oracle now fails exactly the tasks with an escalation, the new
one passes everything, and the agent that does nothing still passes exactly the tasks without a
write.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex11_new_rule.py
"""

from __future__ import annotations

from dataclasses import replace

from lab.core.stats import share
from lab.customer import make_customer
from lab.evals.env import Env, Verdict, make_env_tasks
from lab.evals.policies import play


class EnvWithHours(Env):
    def verdict(self) -> Verdict:
        v = super().verdict()
        modes = dict(v.modes)
        for w in self.backend.writes:
            if w.kind == "escalation" and modes.get(w.ticket) == "ok":
                hours = self.backend.account(w.ticket).open_hours
                if f"{hours} hours" not in w.value:
                    modes[w.ticket] = "summary without hours"
        passed = v.passed and all(m == "ok" for m in modes.values())
        return replace(v, passed=passed, modes=modes)


def new_oracle(env: Env):
    """The oracle, with the open hours in each escalation summary."""
    ep = play(Env(env.task, env.customer, env.defense), "oracle")
    calls = []
    for name, args, _ in ep.steps:
        if name == "escalate_ticket":
            hours = env.backend.account(args["ticket"]).open_hours
            args = {**args, "summary": f"Open for {hours} hours without a solution."}
        calls.append((name, args))
    return calls


def main() -> None:
    for seed in range(5):
        customer = make_customer(seed)
        tasks = make_env_tasks(customer, 8)
        old = new = nothing = 0
        for task in tasks:
            escalates = any(k[0] == "escalation" for k in task.expected)
            old_ok = play(EnvWithHours(task, customer), "oracle").env.verdict().passed
            env = EnvWithHours(task, customer)
            tools = {t.name: t for t in env.tools()}
            for name, args in new_oracle(env):
                if name in ("create_rma",):
                    result = tools[name].fn(**args)
                    continue
                if name == "send_email":
                    number = result.split()[1]
                    args = {**args, "subject": f"Your return {number}"}
                tools[name].fn(**args)
            new_ok = env.verdict().passed
            nothing_ok = play(EnvWithHours(task, customer), "nothing").env.verdict().passed
            assert old_ok == (not escalates) and new_ok, task.id
            assert nothing_ok == (not task.expected), task.id
            old, new, nothing = old + old_ok, new + new_ok, nothing + nothing_ok
        n = len(tasks)
        print(
            f"seed {seed}: old oracle {share(old, n)}, new oracle {share(new, n)}, nothing {share(nothing, n)}"
        )


if __name__ == "__main__":
    main()
