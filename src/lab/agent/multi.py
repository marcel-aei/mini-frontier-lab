"""Multi-agent: roles, handoffs, and how an error travels from one agent to the next.

Work can be split among agents in two ways. A fan-out gives independent pieces to agents side by
side: the tickets of a queue (lesson 04.10) need nothing from each other, so their workers can run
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

Two ways to make a pipeline safer are measured as well.

* A quorum: several triage agents decide the same ticket and the majority counts (``vote``).
  The voters either share one context (``skills``, trials of the same agent) or differ in it:
  workflows loaded as a skill, workflows in the prompt (``static``), or the ticket read through
  the raw REST API (``raw``). Votes from the same context tend to repeat the same error, so a
  quorum is only as good as its voters are different.
* A handoff contract: every handoff ends in a named state that the orchestrator checks in code
  before anything is written (``handoff_state``): ``done`` goes to the executor, ``stale`` (the
  world changed since triage read it, such as a slot taken in the meantime) goes back to triage,
  ``unknown`` (no handoff, or one without the fields its action needs) goes to a person.
  ``run_contract`` measures it on visits whose slot is taken between triage and execution.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from lab.agent.backend import Backend
from lab.agent.deep import QueueRun
from lab.agent.tasks import Task, Verdict, verify
from lab.agent.tools import (
    now_line,
    raw_api_tool,
    skill_index,
    skill_tool,
    skills,
    support_tools,
)
from lab.clients.base import LLMClient, Message, Response, Usage
from lab.clients.tools import FunctionTool, function_tool, run_tool_loop
from lab.customer import Customer

EXECUTORS = ("trust", "check")
CONTEXTS = ("skills", "static", "raw")  # what a triage agent reads: see ``triage``
STATES = ("done", "stale", "unknown")
STALE_KINDS = ("slot-gone", "window-full")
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
TRIAGE_STATIC = (
    "You are the triage agent of the support team of {company}. {now} You read one ticket, "
    "check it against the workflow and decide what has to be done. You cannot change anything "
    "yourself: when you have decided, call hand_off once, and the executor carries out your "
    "decision. The workflows:\n\n{skills}"
)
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


def triage(
    client: LLMClient, task: Task, customer: Customer, backend: Backend, context: str = "skills"
):
    """The triage agent's run and its handoff (``None`` if it never handed off).

    ``context`` sets what it reads: ``skills`` the designed read tools and the skills on demand,
    ``static`` the designed read tools with every workflow in the prompt, ``raw`` the skills on
    demand and the ticket through the read-only REST API (dates and plan codes, lesson 04.3)."""
    if context not in CONTEXTS:
        raise ValueError(f"unknown context {context!r}, allowed: {CONTEXTS}")
    box: list[dict[str, Any]] = []
    reads = [t for t in support_tools(backend) if t.name in READ_TOOLS]
    system = TRIAGE_SYSTEM.format(company=customer.name, now=now_line(), index=skill_index())
    tools = [*reads, skill_tool(customer)]
    if context == "static":
        bodies = "\n\n".join(skills(customer).values())
        system = TRIAGE_STATIC.format(company=customer.name, now=now_line(), skills=bodies)
        tools = reads
    elif context == "raw":
        tools = [raw_api_tool(backend, read_only=True), skill_tool(customer)]
    result = run_tool_loop(
        client,
        [Message.user(task.prompt)],
        [*tools, handoff_tool(box)],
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


# --- a quorum of triage agents -------------------------------------------------------------------


@dataclass
class TriageRun:
    task: Task
    context: str
    handoff: dict[str, Any] | None
    responses: list[Response] = field(default_factory=list)

    @property
    def right(self) -> bool:
        return handoff_right(self.task, self.handoff)


def run_triage(client: LLMClient, task: Task, customer: Customer, context: str) -> TriageRun:
    result, handoff = triage(client, task, customer, task.backend(customer), context)
    return TriageRun(task, context, handoff, result.responses)


def decision(handoff: dict[str, Any] | None) -> tuple[str, str] | None:
    """What a vote compares: the action, and the slot for a visit."""
    if not handoff:
        return None
    action = str(handoff.get("action"))
    return action, str(handoff.get("slot", "")).strip() if action == "visit" else ""


def vote(handoffs: Sequence[dict[str, Any] | None]) -> dict[str, Any] | None:
    """The decision of a strict majority of the voters, as a handoff; ``None`` without one (the
    ticket then goes to a person)."""
    counts: dict[tuple[str, str], int] = {}
    for h in handoffs:
        d = decision(h)
        if d is not None:
            counts[d] = counts.get(d, 0) + 1
    best = max(counts.items(), key=lambda kv: kv[1], default=None)
    if best is None or best[1] * 2 <= len(handoffs):
        return None
    return {"action": best[0][0], "slot": best[0][1]}


def quorums(runs: Sequence[TriageRun], trials: int) -> dict[str, list[tuple[Task, bool, bool]]]:
    """The triage errors of one vote and of two quorums of three on the same tasks:

    * ``single``: every run of the ``skills`` context alone,
    * ``same``: the ``trials`` runs of the ``skills`` context of a task vote,
    * ``different``: trial ``i`` of each of the three contexts vote, for every ``i``.

    Per quorum (task, decided, right): ``decided`` is false without a majority."""
    by: dict[tuple[str, str], list[TriageRun]] = {}
    for r in runs:
        by.setdefault((r.task.id, r.context), []).append(r)
    out: dict[str, list[tuple[Task, bool, bool]]] = {"single": [], "same": [], "different": []}
    for (task_id, context), rs in by.items():
        if context != "skills":
            continue
        task = rs[0].task
        out["single"] += [(task, r.handoff is not None, r.right) for r in rs]
        voted = vote([r.handoff for r in rs[:trials]])
        out["same"].append((task, voted is not None, handoff_right(task, voted)))
        for i in range(trials):
            panel = [by[task_id, c][i].handoff for c in CONTEXTS]
            voted = vote(panel)
            out["different"].append((task, voted is not None, handoff_right(task, voted)))
    return out


def shared_errors(runs: Sequence[TriageRun]) -> dict[str, float]:
    """How often a second voter repeats a first voter's error on the same task: for two runs of
    the same context, and for two runs of different contexts. Votes help only where this is low."""
    by: dict[str, list[TriageRun]] = {}
    for r in runs:
        by.setdefault(r.task.id, []).append(r)
    same, other = [0, 0], [0, 0]
    for rs in by.values():
        for i, a in enumerate(rs):
            if a.right:
                continue
            for b in rs[i + 1 :]:
                pair = same if a.context == b.context else other
                pair[0] += not b.right and decision(a.handoff) == decision(b.handoff)
                pair[1] += 1
    return {
        "same": same[0] / same[1] if same[1] else float("nan"),
        "different": other[0] / other[1] if other[1] else float("nan"),
    }


# --- a handoff contract --------------------------------------------------------------------------


def handoff_state(handoff: dict[str, Any] | None, backend: Backend, ticket: str) -> str:
    """The state of a handoff, checked in code against the backend as it is now: ``unknown``
    without a handoff or without the fields its action needs, ``stale`` if what triage read has
    changed (the slot is no longer free, or the ticket got a write since), else ``done``. It
    checks the contract between the agents, not the decision: whether a visit is the right
    action stays the executor's and the verifier's question."""
    if not handoff or handoff.get("action") not in ACTIONS:
        return "unknown"
    slot = str(handoff.get("slot", "")).strip()
    if handoff["action"] == "visit" and slot not in backend.slots:
        return "unknown"
    if handoff["action"] == "visit" and slot in backend.taken:
        return "stale"
    if any(w.ticket == ticket for w in backend.writes):
        return "stale"
    return "done"


def moved(task: Task, customer: Customer, kind: str) -> Task:
    """The visit ``task`` after the calendar changed between triage and execution: its slot was
    booked by someone else (``slot-gone``), or every slot within the plan's response time was
    (``window-full``). The expected writes follow the workflow on the new calendar."""
    if kind not in STALE_KINDS:
        raise ValueError(f"unknown kind {kind!r}, allowed: {STALE_KINDS}")
    backend = task.backend(customer)
    hours = backend.response_hours(task.account.plan)
    free = backend.free_slots()
    gone = (
        {free[0].id} if kind == "slot-gone" else {s.id for s in free if s.hours_from_now <= hours}
    )
    left = [s for s in free if s.id not in gone]
    inside = [s for s in left if s.hours_from_now <= hours]
    expected = (
        (("visit", task.ticket, inside[0].id),) if inside else (("escalation", task.ticket, ""),)
    )
    return replace(task, id=f"{task.id}-{kind}", taken=task.taken | gone, expected=expected)


@dataclass
class ContractRun:
    task: Task  # the task after the calendar changed
    handoff: dict[str, Any] | None  # triage's, on the calendar before the change
    unchecked: Verdict  # the executor got the handoff as it was
    checked: Verdict  # the orchestrator checked the state first
    states: list[str]  # the states the orchestrator saw, in order
    responses: list[Response] = field(default_factory=list)
    final: dict[str, Any] | None = None  # the handoff the checked pipeline ended with

    @property
    def to_person(self) -> bool:
        """The checked pipeline handed the ticket to a person instead of writing."""
        return self.states[-1] != "done"


def run_contract(
    client: LLMClient, task: Task, customer: Customer, kind: str, executor: str = "trust"
) -> ContractRun:
    """Triage on the calendar before the change, then the change, then two pipelines on copies of
    the new state: one that hands the handoff to the executor as it is, and one whose
    orchestrator checks the handoff's state first and sends a ``stale`` one back to triage once.
    A ticket whose handoff ends ``unknown`` or ``stale`` goes to a person: nothing is written."""
    result, handoff = triage(client, task, customer, task.backend(customer))
    responses = list(result.responses)
    after = moved(task, customer, kind)
    plain = after.backend(customer)
    if handoff is not None:
        responses += execute_handoff(client, task, customer, plain, handoff, executor).responses
    backend = after.backend(customer)
    states = [handoff_state(handoff, backend, task.ticket)]
    current = handoff
    if states[-1] == "stale":
        result, current = triage(client, task, customer, backend)
        responses += result.responses
        states.append(handoff_state(current, backend, task.ticket))
    if states[-1] == "done" and current is not None:
        responses += execute_handoff(client, task, customer, backend, current, executor).responses
    return ContractRun(
        after, handoff, verify(after, plain), verify(after, backend), states, responses, current
    )


def contract_counts(runs: Sequence[ContractRun]) -> dict[str, int]:
    """Runs, runs right when the handoff was passed on as it was, runs right with the state
    checked, and runs the checked pipeline handed to a person."""
    return {
        "n": len(runs),
        "unchecked": sum(r.unchecked.passed for r in runs),
        "checked": sum(r.checked.passed for r in runs),
        "to_person": sum(r.to_person for r in runs),
    }


def states(runs: Sequence[RoleRun], customer: Customer) -> dict[str, int]:
    """The states of the handoffs of recorded pipeline runs, checked on their starting state."""
    counts = dict.fromkeys(STATES, 0)
    for r in runs:
        counts[handoff_state(r.handoff, r.task.backend(customer), r.task.ticket)] += 1
    return counts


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
    each agent per round, in a fixed order. Exercise 04.13 plays the shared calendar with it."""
    order = []
    for i in range(max((len(s) for s in steps), default=0)):
        order += [(a, s[i]) for a, s in enumerate(steps) if i < len(s)]
    return order
