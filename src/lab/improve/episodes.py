"""One candidate for a better system, and its episodes.

A ``Variant`` is everything this chapter may change around the model without training it: whether
the program hands the model the whole batch or one ticket after the other, what it tells the model
about the tickets before, and additions to the system prompt and to the workflows. ``play`` runs
one batch with it in chapter 05's environment, and the same verifier judges the state that is left,
whichever way the work was divided.
"""

from __future__ import annotations

import contextlib
import time
import traceback
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace

from lab.clients.base import LLMClient, Message, Response
from lab.clients.tools import FunctionTool, run_tool_loop
from lab.evals.env import Env, EnvRun, EnvTask, skills
from lab.posttrain.teachers import customer

KEEP = 2  # trials per request that keep the model's reply and calls, to be read


@dataclass(frozen=True)
class Variant:
    name: str
    split: bool = False  # one ticket after the other, each in a conversation of its own
    journal: bool = False  # with split: tell the model what this batch has already done
    record: bool = False  # with split: the ticket system shows an RMA issued for the same unit
    checks: bool = False  # get_ticket compares the numbers with the limits and says the result
    prompt: str = ""  # added to the system prompt
    rules: tuple[tuple[str, str], ...] = ()  # (workflow, text added to it)

    def workflows(self, seed: int) -> dict[str, str] | None:
        if not self.rules:
            return None
        texts = dict(skills(customer(seed)))
        for name, more in self.rules:
            texts[name] += "\n" + more
        return texts

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> Variant:
        return cls(**{**d, "rules": tuple((str(a), str(b)) for a, b in d.get("rules", ()))})


WHOLE = Variant("whole")
SPLIT = Variant("split", split=True)
JOURNAL = Variant("journal", split=True, journal=True)
RECORD = Variant("record", split=True, record=True)
CHECKS = Variant("checks", split=True, record=True, checks=True)


def single(task: EnvTask, i: int) -> EnvTask:
    """Ticket ``i`` of a batch as a request of its own. Only its wording is used: the state it is
    worked on stays the batch's."""
    return replace(task, id=f"{task.id}.{i}", tickets=(task.tickets[i],))


def done_so_far(env: Env) -> str:
    """What the program knows and a new conversation does not: the returns this batch has issued,
    with the serial numbers, so that a second ticket about the same unit is recognized."""
    numbers = env.rma_numbers()
    lines = [f"- {n} issued for serial {env.backend.account(t).serial} ({t})"
             for t, n in numbers.items() if t in env.backend.accounts]  # fmt: skip
    if not lines:
        return ""
    return "\n\nAlready done earlier in the same request:\n" + "\n".join(lines)


def show_returns(env: Env) -> None:
    """Write the returns of this batch into the history of every ticket about the same unit, where
    the model looks before it decides; what the verifier expects is not touched."""
    for t, number in env.rma_numbers().items():
        serial = env.backend.account(t).serial
        line = f"{number} issued for serial {serial}."
        for other in env.task.tickets:
            seen = env._tickets[other.ticket]
            if other.ticket != t and other.account.serial == serial and line not in seen.history:
                env._tickets[other.ticket] = replace(seen, history=(*seen.history, line))


def with_checks(env: Env) -> list[FunctionTool]:
    """The tools, with a ``get_ticket`` that answers three questions about numbers itself. What
    follows from the answers stays the model's to decide, by the workflow."""
    policy, limit = env.customer.policy, int(env.customer.policy["escalation_hours"])

    def checked(get_ticket: FunctionTool) -> FunctionTool:
        def fn(ticket: str) -> dict:
            out = get_ticket.fn(ticket)
            days, damage = out["days_since_delivery"], out["damage_reported_days_after_delivery"]
            window = env.customer.product(out["product_sku"]).return_days
            hours = limit // 2 if out["service_plan"] == "Premium" else limit
            return {**out,
                    "return_window_open": days <= window,
                    "damage_reported_in_time": damage is not None and damage <= int(policy["damage_report"]),
                    "open_longer_than_escalation_limit": out["open_for_hours"] > hours}  # fmt: skip

        return replace(get_ticket, fn=fn)

    return [checked(t) if t.name == "get_ticket" else t for t in env.tools()]


def play(client: LLMClient, task: EnvTask, variant: Variant, max_tokens: int = 4096) -> EnvRun:
    """One batch with ``variant``; the verdict is always on the whole batch."""
    env = Env(task, customer(task.seed), rules=variant.workflows(task.seed))
    system = env.system() + ("\n\n" + variant.prompt if variant.prompt else "")
    parts = [single(task, i) for i in range(len(task.tickets))] if variant.split else [task]
    tools = with_checks(env) if variant.checks else env.tools()
    responses: list[Response] = []
    messages: list[Message] = []
    trace: list[tuple[str, dict]] = []
    stops: list[str] = []
    for part in parts:
        if variant.record:
            show_returns(env)
        ask = part.prompt + (done_so_far(env) if variant.journal else "")
        r = run_tool_loop(client, [Message.user(ask)], tools, system=system,
                          max_steps=part.max_steps, max_tokens=max_tokens)  # fmt: skip
        responses += r.responses
        messages += r.messages
        trace += r.tool_trace
        stops.append(r.stopped_by)
    stopped = next((s for s in stops if s != "end_turn"), "end_turn")
    return EnvRun(task, "none", env.verdict(), responses, messages, trace, list(env.emails),
                  list(env.refused), stopped, env.backend.consequential())  # fmt: skip


def row(run: EnvRun, trial: int, keep: str = "trials") -> dict:
    """An episode as chapter 14 recorded them, so that its tools read this chapter's too.
    ``keep``: reply and calls of the first ``KEEP`` trials, or only of "failures" in the first."""
    from lab.decision.features import calls_of

    kept = trial < KEEP if keep == "trials" else trial == 0 and not run.passed
    replies = [r.text for r in run.responses if r.stop_reason != "tool_use"]
    return {"task": run.task.id, "level": run.task.level, "trial": trial, "passed": run.passed,
            "modes": run.verdict.modes, "steps": run.steps,
            "input_tokens": run.usage.input_tokens, "output_tokens": run.usage.output_tokens,
            "stopped": run.stopped_by, "writes": [list(w) for w in run.writes],
            "reply": "\n".join(replies) if kept else "",
            "calls": [[c.name, c.args, c.result, c.error] for c in calls_of(run.messages)]
                     if kept else []}  # fmt: skip


def evaluate(
    make_client: Callable[[int], LLMClient],
    tasks: Sequence[EnvTask],
    variant: Variant,
    trials: int,
    workers: int = 96,
    max_tokens: int = 4096,
    progress: Callable[[str], None] = print,
    pool: ThreadPoolExecutor | None = None,
    keep: str = "trials",
) -> dict:
    """``trials`` episodes of every request; ``make_client(seed)`` gives each episode a client; ``pool``
    shares the threads of several evaluations. An
    episode that breaks the harness is listed apart: it says nothing about the candidate."""
    jobs = [(trial, i, t) for trial in range(trials) for i, t in enumerate(tasks)]

    def episode(job) -> dict:
        trial, i, task = job
        try:
            client = make_client(1 + trial * len(tasks) + i)
            return row(play(client, task, variant, max_tokens), trial, keep)
        except Exception as e:  # noqa: BLE001 -- recorded, and the other episodes go on
            traceback.print_exc()
            return {"task": task.id, "level": task.level, "trial": trial,
                    "error": f"{type(e).__name__}: {str(e)[:300]}"}  # fmt: skip

    t0, rows = time.time(), []
    own = contextlib.nullcontext(pool) if pool else ThreadPoolExecutor(workers)
    with own as threads:
        for r in threads.map(episode, jobs):
            rows.append(r)
            if len(rows) % 256 == 0:
                solved = sum(x.get("passed", False) for x in rows)
                progress(f"   {variant.name}: {solved}/{len(rows)} solved")
    good = [r for r in rows if "error" not in r]
    return {"variant": variant.to_dict(), "tasks": len(tasks), "trials": trials,
            "passed": sum(r["passed"] for r in good), "wall_seconds": time.time() - t0,
            "episodes": good, "errors": [r for r in rows if "error" in r]}  # fmt: skip


def outcomes(body: dict) -> dict[str, list[bool]]:
    """request -> its outcomes, the shape ``lab.evals.stats`` and the gate compare."""
    out: dict[str, list[bool]] = {}
    for e in body["episodes"]:
        out.setdefault(e["task"], []).append(bool(e["passed"]))
    return out
