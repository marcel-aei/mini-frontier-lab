"""Solution to exercise 04.4: a crash after the model answered, before the journal has it.

The fourth phase sits between the model call and the journal entry of its response. The
response is lost, but nothing has been executed yet. ``LosingClient`` wraps the oracle and
raises ``Crash`` after the model has answered at one step, once.

* **resume** finds no response for that step in the journal and calls the model again: one extra
  model call, no repeated write. The same holds with keys. A model that answers differently the
  second time is harmless here, because none of the lost response's tool calls ran.
* **restart** repeats every write made before the crash, as in the other phases.

The same check runs at every write of every task for the five customers of lesson 04.4.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex04_crash_in_model_call.py
"""

from __future__ import annotations

from dataclasses import dataclass

from lab.agent import make_tasks, verify
from lab.agent.durable import Crash, Journal, OracleClient, _loop, write_tools
from lab.core.stats import share
from lab.customer import make_customer


@dataclass
class LosingClient:
    inner: OracleClient
    step: int
    fired: bool = False

    def complete(self, messages, **kwargs):
        response = self.inner.complete(messages, **kwargs)
        step = sum(1 for m in messages if m.role == "assistant")
        if step == self.step and not self.fired:
            self.fired = True
            raise Crash  # the response is lost before the journal sees it
        return response


def run(task, customer, strategy: str, step: int) -> tuple[bool, int, int]:
    """(clean, repeated writes, model calls) after a crash in the model call at ``step``."""
    backend = task.backend(customer)
    oracle = OracleClient(task)
    client = LosingClient(oracle, step)
    tools = write_tools(backend, f"run-{task.id}" if strategy == "resume+keys" else None)
    journal = Journal()
    try:
        _loop(client, task, tools, journal, None)
    except Crash:
        _loop(client, task, tools, Journal() if strategy == "restart" else journal, None)
    kinds = [(w.kind, w.ticket) for w in backend.writes]
    repeated = len(kinds) - len(set(kinds))
    return verify(task, backend).passed and repeated == 0, repeated, oracle.calls


def main() -> None:
    for strategy in ("restart", "resume", "resume+keys"):
        clean = runs = repeated = calls = 0
        for seed in range(5):
            customer = make_customer(seed)
            for task in make_tasks(customer):
                for step in range(1, len(OracleClient(task).plan()) + 1):
                    ok, rep, n = run(task, customer, strategy, step)
                    clean, runs, repeated, calls = clean + ok, runs + 1, repeated + rep, calls + n
        print(
            f"{strategy:<12} clean {share(clean, runs):<22} repeated writes {repeated:<4}"
            f"model calls {calls / runs:.2f} per run"
        )
        if strategy != "restart":
            assert clean == runs and repeated == 0
    print("\nA lost response costs resume one more model call and no repeated write.")


if __name__ == "__main__":
    main()
