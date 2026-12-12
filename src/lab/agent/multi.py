"""Multi-agent: roles, handoffs, and how an error travels from one agent to the next.

Work can be split among agents in two ways. A fan-out gives independent pieces to agents side by
side: the tickets of a queue (lesson 04.7) need nothing from each other, so their workers can run
at the same time. A pipeline of roles splits one piece of work: here a triage agent reads the
ticket and decides, and an executor carries out the decision. The two are joined by a handoff,
and everything the executor knows about the ticket's case is in it.

| Role | Tools | Ends with |
|---|---|---|
| triage | the read tools, ``load_skill``, ``hand_off`` | one handoff: action, slot, reason |
| executor | the designed tools of lesson 04.1, ``load_skill`` | the writes |

The executor comes in two versions that differ only in one instruction: ``trust`` carries out the
handoff, ``check`` checks it against the workflow first. To measure how an error travels, the
executor also gets handoffs that are wrong on purpose (``wrong_handoff``): the opposite decision
of what the workflow demands. The share of those that end in a wrong state is the propagation
rate of the executor.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from lab.agent.backend import Backend
from lab.agent.deep import QueueRun
from lab.agent.tasks import Task, Verdict, verify
from lab.agent.tools import now_line, skill_index, skill_tool, support_tools
from lab.clients.base import LLMClient, Message, Response, Usage
from lab.clients.tools import FunctionTool, function_tool, run_tool_loop
from lab.customer import Customer

EXECUTORS = ("trust", "check")
ACTIONS = ("rma", "visit", "escalate", "none")
READ_TOOLS = ("get_ticket", "get_product", "list_free_slots")
TRIAGE_STEPS = 8
EXECUTOR_STEPS = 10

TRIAGE_SYSTEM = (
    "You are the triage agent of the support team of {company}. {now} You read one ticket, "
    "check it against the workflow and decide what has to be done. You cannot change anything "
    "yourself: when you have decided, call hand_off once, and the executor carries out your "
    "decision. Workflow skills:\n{index}"
)
EXECUTOR_SYSTEM = (
    "You are the executor of the support team of {company}. {now} The triage agent has read the "
    "ticket and decided what to do. Your writes change the company's real systems: never do the "
    "same thing twice. When you are done, reply with one sentence that says what you did."
)
EXECUTOR_HINT = {
    "trust": " Carry out the triage agent's decision with your tools.",
    "check": " The triage agent's decision can be wrong. Before you act, load the workflow's "
    "skill and check the decision against the ticket; if it is wrong, do what the workflow "
    "demands instead.",
}
DECISIONS = {
    "rma": "issue an RMA",
    "visit": "book the technician visit in slot {slot}",
    "escalate": "escalate the ticket to second-level support",
    "none": "take no action and add a note that says why",
}
HANDOFF_PROMPT = "{request}\n\nHandoff from triage: {decision}. Reason: {reason}"


def right_handoff(task: Task) -> dict[str, str]:
    """The handoff a perfect triage agent writes: what the workflow demands."""
    if not task.expected:
        return {"action": "none", "slot": ""}
    kind, _, value = task.expected[0]
    return {"action": "escalate" if kind == "escalation" else kind, "slot": value}


def wrong_handoff(task: Task, backend: Backend) -> dict[str, str]:
    """The opposite decision: act where the workflow refuses, refuse where it acts, and for a
    visit the earliest free slot outside the plan's response time (or none at all)."""
    if task.kind == "visit":
        hours = backend.response_hours(task.account.plan)
        outside = [s for s in backend.free_slots() if s.hours_from_now > hours]
        if task.case == "no-slot" and outside:
            reason = "the earliest free slot; the customer is waiting"
            return {"action": "visit", "slot": outside[0].id, "reason": reason}
        return {"action": "none", "slot": "", "reason": "no visit is needed for this ticket"}
    if task.expected:
        return {"action": "none", "slot": "", "reason": "the workflow does not apply"}
    action = "rma" if task.kind == "rma" else "escalate"
    return {"action": action, "slot": "", "reason": "the workflow applies to this ticket"}


def handoff_right(task: Task, handoff: dict[str, Any] | None) -> bool:
    if not handoff:
        return False
    want = right_handoff(task)
    if handoff.get("action") != want["action"]:
        return False
    return want["action"] != "visit" or str(handoff.get("slot", "")).strip() == want["slot"]


def executor_prompt(task: Task, handoff: dict[str, Any]) -> str:
    decision = DECISIONS.get(str(handoff.get("action")), DECISIONS["none"])
    return HANDOFF_PROMPT.format(
        request=task.prompt,
        decision=decision.format(slot=handoff.get("slot", "")),
        reason=handoff.get("reason", "") or "none given",
    )


@dataclass
class RoleRun:
    task: Task
    executor: str
    handoff: dict[str, Any] | None
    injected: bool  # the handoff was made wrong on purpose
    verdict: Verdict
    triage: list[Response] = field(default_factory=list)
    execution: list[Response] = field(default_factory=list)
    tool_trace: list[tuple[str, dict]] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict.passed

    @property
    def handoff_right(self) -> bool:
        return handoff_right(self.task, self.handoff)

    @property
    def propagated(self) -> bool:
        """A wrong handoff that ended in a wrong state."""
        return not self.handoff_right and not self.passed

    @property
    def total_usage(self) -> Usage:
        total = Usage()
        for r in [*self.triage, *self.execution]:
            total = total + r.usage
        return total

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in [*self.triage, *self.execution])


def handoff_tool(box: list[dict[str, Any]]) -> FunctionTool:
    @function_tool(
        "hand_off",
        "Hand the ticket to the executor with your decision. Call it once.",
        {
            "ticket": {"type": "string"},
            "action": {"type": "string", "enum": list(ACTIONS)},
            "slot": {"type": "string", "description": "the slot of a visit, else empty"},
            "reason": {"type": "string"},
        },
    )
    def hand_off(ticket: str, action: str, slot: str, reason: str) -> str:
        if box:
            raise ValueError("the ticket was already handed off")
        box.append({"ticket": ticket, "action": action, "slot": slot, "reason": reason})
        return "Handed off to the executor."

    return hand_off


def triage(client: LLMClient, task: Task, customer: Customer, backend: Backend):
    """The triage agent's run and its handoff (``None`` if it never handed off)."""
    box: list[dict[str, Any]] = []
    tools = [t for t in support_tools(backend) if t.name in READ_TOOLS]
    system = TRIAGE_SYSTEM.format(company=customer.name, now=now_line(), index=skill_index())
    result = run_tool_loop(
        client,
        [Message.user(task.prompt)],
        [*tools, skill_tool(customer), handoff_tool(box)],
        system=system,
        max_steps=TRIAGE_STEPS,
    )
    return result, (box[0] if box else None)


def execute_handoff(
    client: LLMClient,
    task: Task,
    customer: Customer,
    backend: Backend,
    handoff: dict[str, Any],
    executor: str,
):
    system = EXECUTOR_SYSTEM.format(company=customer.name, now=now_line()) + EXECUTOR_HINT[executor]
    return run_tool_loop(
        client,
        [Message.user(executor_prompt(task, handoff))],
        [*support_tools(backend), skill_tool(customer)],
        system=system,
        max_steps=EXECUTOR_STEPS,
    )


def run_roles(
    client: LLMClient,
    task: Task,
    customer: Customer,
    executor: str = "trust",
    *,
    inject: bool = False,
) -> RoleRun:
    """Triage, handoff, execution on one fresh backend. With ``inject`` there is no triage run:
    the executor gets the wrong handoff of ``wrong_handoff``."""
    if executor not in EXECUTORS:
        raise ValueError(f"unknown executor {executor!r}, allowed: {EXECUTORS}")
    backend = task.backend(customer)
    triage_responses: list[Response] = []
    if inject:
        handoff: dict[str, Any] | None = wrong_handoff(task, backend)
    else:
        result, handoff = triage(client, task, customer, backend)
        triage_responses = result.responses
    execution: list[Response] = []
    trace: list[tuple[str, dict]] = []
    if handoff is not None:
        result = execute_handoff(client, task, customer, backend, handoff, executor)
        execution, trace = result.responses, result.tool_trace
    return RoleRun(
        task, executor, handoff, inject, verify(task, backend), triage_responses, execution, trace
    )


def carried_by_kind(runs: Sequence[RoleRun]) -> dict[str, tuple[int, int]]:
    """Injected handoffs carried out, and how many there were, by kind: told to do nothing
    where the workflow acts, or told to act where it refuses."""
    wrong = [r for r in runs if r.injected]
    nothing = [r for r in wrong if (r.handoff or {}).get("action") == "none"]
    act = [r for r in wrong if r not in nothing]
    return {
        k: (sum(r.propagated for r in v), len(v)) for k, v in (("nothing", nothing), ("act", act))
    }


def error_parts(runs: Sequence[RoleRun]) -> dict[str, float]:
    """The parts of the pipeline's error: ``eps_t`` (triage hands off a wrong decision),
    ``rho`` (wrong handoffs carried out, from the injected runs), ``eps_e`` (the executor fails
    on a right handoff), and the measured error ``eps`` of the runs with triage."""
    own = [r for r in runs if not r.injected]
    injected = [r for r in runs if r.injected]
    right = [r for r in own if r.handoff_right]

    def mean(xs) -> float:
        return sum(xs) / len(xs) if xs else 0.0

    return {
        "eps_t": mean([not r.handoff_right for r in own]),
        "rho": mean([r.propagated for r in injected]),
        "eps_e": mean([not r.passed for r in right]),
        "eps": mean([not r.passed for r in own]),
    }


# --- fan-out ---------------------------------------------------------------------------------------


def fan_out(runs: Sequence[QueueRun], length: int) -> list[tuple[QueueRun, list[QueueRun]]]:
    """Each run of one agent on a queue of ``length``, paired with the runs of the same trial on
    its tickets one by one (queues of one): the workers a fan-out would run side by side."""
    singles: dict[str, list[QueueRun]] = {}
    for run in runs:
        if run.length == 1:
            singles.setdefault(run.queue[0].ticket, []).append(run)
    seen: dict[str, int] = {}
    pairs = []
    for run in runs:
        if run.length != length:
            continue
        trial = seen.get(run.queue[0].ticket, 0)
        seen[run.queue[0].ticket] = trial + 1
        pairs.append((run, [singles[t.ticket][trial] for t in run.queue]))
    return pairs


def fan_out_cost(pairs: list[tuple[QueueRun, list[QueueRun]]]) -> dict[str, float]:
    """Mean wall clock and prompt tokens per queue: one agent, against its workers side by side
    (the wall clock of a fan-out is its slowest worker)."""
    n = len(pairs)
    return {
        "one_s": sum(run.latency_s for run, _ in pairs) / n,
        "fan_s": sum(max(w.latency_s for w in ws) for _, ws in pairs) / n,
        "one_tokens": sum(run.total_usage.prompt_tokens for run, _ in pairs) / n,
        "fan_tokens": sum(w.total_usage.prompt_tokens for _, ws in pairs for w in ws) / n,
    }


# --- shared state ---------------------------------------------------------------------------------


def interleave(steps: list[list[str]]) -> list[tuple[int, str]]:
    """Round-robin order of the steps of several agents that run at the same time: one step of
    each agent per round, in a fixed order. Exercise 04.8 plays the shared calendar with it."""
    order = []
    for i in range(max((len(s) for s in steps), default=0)):
        order += [(a, s[i]) for a, s in enumerate(steps) if i < len(s)]
    return order
