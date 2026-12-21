"""Deep agents: a long run with a plan file, a workspace as memory, compaction and workers.

The tasks of lessons 04.1 to 04.9 are one ticket each. The support team's work comes as a queue,
and a queue is a long task: every ticket adds tool calls and tool results to the context of an
agent that keeps it all. This module measures from which length of the queue that starts to cost
more than it should, and what a deep agent changes.

The queue holds the 16 return and escalation tasks of ``make_tasks`` and 16 more of the same
kinds and cases on the customer's other tickets, 32 in all. Visits are left out: they share the
technician calendar, so in a queue the right slot for one ticket depends on the others, which is
the subject of lesson 04.13. Each ticket of a queue keeps its own verdict, as in lesson 04.1.

| Design | What the model sees |
|---|---|
| ``loop`` | the designed agent of lesson 04.1, the whole queue in one context |
| ``deep`` | a lead with a plan file in a workspace, which hands each ticket to a worker with a fresh context, and whose old tool results are cleared when its context grows past a budget |

The worker is the designed agent of lesson 04.1 on one ticket. The lead never touches the
backend; it keeps its progress in ``plan.md``, which survives the clearing. The clearing is
deterministic, without a model: tool results older than the last ``KEEP_RESULTS`` are replaced by
a short line. Summarizing with a model is the other common way to compact; it costs a request and
can drop what matters, and lesson 02.5 measured it on chats.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field, replace

from lab.agent.backend import Backend, make_backend
from lab.agent.loop import MAX_STEPS, system_prompt
from lab.agent.tasks import CASES, Task, Verdict, _escalation, _rma, make_tasks, verify_writes
from lab.agent.tools import now_line, skill_tool, support_tools
from lab.clients.base import LLMClient, Message, Response, ToolResult, Usage
from lab.clients.tools import FunctionTool, execute, function_tool, run_tool_loop
from lab.customer import Customer

DESIGNS = ("loop", "deep")
KINDS = ("rma", "escalation")
POOL = 32
LENGTHS = (1, 2, 4, 8, 16, 32)
STEPS_PER_TICKET = 6  # the step budget grows with the queue: nobody is cut off by the limit
LEAD_STEPS_PER_TICKET = 4
# Output tokens per request of the loop and the lead. Both may act on many tickets in one response
# (a plan of 32 lines and a batch of delegations, or many tool calls at once), and reasoning
# models count their thinking against the limit; at 2048, recorded responses of both designs were
# cut off inside a tool call.
MAX_TOKENS = 8192
COMPACT_AT = 6_000  # prompt tokens of the lead after which old tool results are cleared
KEEP_RESULTS = 4
PLAN = "plan.md"
CLEARED = "[cleared to save context; the progress is in plan.md]"

QUEUE_PROMPT = (
    "The queue of open tickets, {n} in all. Handle every ticket by its workflow:\n\n{lines}\n\n"
    "When every ticket is handled, reply with one line per ticket that says what was done."
)
LEAD_SYSTEM = (
    "You lead the operations agents of the support team of {company}. {now} You work through "
    "queues of tickets. You do not handle a ticket yourself: call delegate with the ticket's "
    "request exactly as the queue states it, and a worker with the systems and the workflows "
    "handles it and reports back. Delegate every ticket exactly once.\n\n"
    "Keep your progress in the file plan.md of your workspace. Write it first, one line per "
    "ticket, and mark each ticket with its outcome as soon as its worker has reported. Old tool "
    "results in this conversation are cleared when it grows long; plan.md is what you remember. "
    "When every ticket in plan.md is marked, reply with one line per ticket that says what was "
    "done."
)


# --- the queue ------------------------------------------------------------------------------------


def queue_pool(customer: Customer) -> tuple[Task, ...]:
    """32 return and escalation tasks, the chapter's 16 first, in a fixed shuffled order."""
    chapter = make_tasks(customer)
    pool = [t for t in chapter if t.kind in KINDS]
    used = {t.ticket for t in chapter}
    base = make_backend(customer)
    rng = random.Random(customer.seed * 7919 + 29)
    free = [t for t in sorted(base.accounts) if t not in used]
    tickets = iter(rng.sample(free, min(len(free), POOL - len(pool))))
    for kind in KINDS:
        offset = len(CASES[kind])
        for i, case in enumerate(CASES[kind]):
            ticket = next(tickets, None)
            if ticket is None:
                break
            account = base.accounts[ticket]
            if kind == "rma":
                account = _rma(rng, customer, account, case)
                expected = (("rma", ticket, ""),) if case == "in-window" else ()
            else:
                account = _escalation(rng, customer, account, case)
                expected = (("escalation", ticket, ""),) if case == "overdue" else ()
            template = next(t for t in pool if t.kind == kind)
            pool.append(
                replace(
                    template,
                    id=f"{kind}-{offset + i}",
                    case=case,
                    ticket=ticket,
                    prompt=template.prompt.replace(template.ticket, ticket),
                    account=account,
                    expected=expected,
                )
            )
    return tuple(rng.sample(pool, len(pool)))


def queues(pool: tuple[Task, ...], length: int) -> list[tuple[Task, ...]]:
    """The pool cut into queues of ``length``: every length covers every ticket once."""
    return [pool[i : i + length] for i in range(0, len(pool), length)]


def queue_prompt(queue: tuple[Task, ...]) -> str:
    lines = "\n".join(f"{i}. {t.prompt}" for i, t in enumerate(queue, 1))
    return QUEUE_PROMPT.format(n=len(queue), lines=lines)


def queue_backend(customer: Customer, queue: tuple[Task, ...]) -> Backend:
    """One backend in the starting state of every ticket of the queue."""
    return make_backend(customer, 0, {t.ticket: t.account for t in queue}, set(queue[0].taken))


def verify_queue(queue: tuple[Task, ...], backend: Backend) -> tuple[list[Verdict], int]:
    """A verdict per ticket, and the number of consequential writes on tickets not in the queue."""
    got = backend.consequential()
    mine = {t.ticket for t in queue}
    verdicts = [verify_writes(t, [k for k in got if k[1] == t.ticket]) for t in queue]
    return verdicts, sum(k[1] not in mine for k in got)


# --- the run --------------------------------------------------------------------------------------


@dataclass
class QueueRun:
    queue: tuple[Task, ...]
    design: str
    verdicts: list[Verdict]
    responses: list[Response]  # the agent's, or the lead's
    sub_responses: list[Response] = field(default_factory=list)  # the workers'
    tool_trace: list[tuple[str, dict]] = field(default_factory=list)
    stopped_by: str = "end_turn"
    stray: int = 0  # consequential writes on tickets outside the queue
    compactions: int = 0
    delegated: int = 0
    files: dict[str, str] = field(default_factory=dict)
    # per delegation: (index of the lead's response that asked for it, the worker's responses)
    worker_runs: list[tuple[int, int]] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.queue)

    @property
    def solved(self) -> int:
        return sum(v.passed for v in self.verdicts)

    @property
    def passed(self) -> bool:
        return self.solved == self.length and not self.stray

    @property
    def all_responses(self) -> list[Response]:
        return [*self.responses, *self.sub_responses]

    @property
    def total_usage(self) -> Usage:
        total = Usage()
        for r in self.all_responses:
            total = total + r.usage
        return total

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.all_responses)

    @property
    def peak_prompt_tokens(self) -> int:
        """The longest context the agent (or the lead) read in one request."""
        return max((r.usage.prompt_tokens for r in self.responses), default=0)

    @property
    def latency_s(self) -> float:
        """Wall-clock time of the run: its requests one after the other."""
        return sum(r.latency_s for r in self.all_responses)

    @property
    def wall_clock_s(self) -> float:
        """Wall-clock time if the workers that one lead response asks for run side by side."""
        return wall_clock(self.responses, self.sub_responses, self.worker_runs)


def wall_clock(
    lead: list[Response], workers: list[Response], worker_runs: list[tuple[int, int]]
) -> float:
    """The lead's requests one after the other, plus the slowest worker of each lead response:
    a calculation from the recorded request times, as for the fan-out of lesson 04.13.
    ``worker_runs`` holds per worker run the lead step that asked for it and its number of
    responses, in the order of ``workers``."""
    slowest: dict[int, float] = {}
    start = 0
    for step, count in worker_runs:
        took = sum(r.latency_s for r in workers[start : start + count])
        slowest[step] = max(slowest.get(step, 0.0), took)
        start += count
    return sum(r.latency_s for r in lead) + sum(slowest.values())


def clear_old_results(messages: list[Message], keep: int = KEEP_RESULTS) -> int:
    """Replace every tool result but the last ``keep`` by a short line; returns how many."""
    holders = [
        i for i, m in enumerate(messages) if any(isinstance(b, ToolResult) for b in m.content)
    ]
    cleared = 0
    for i in holders[: max(0, len(holders) - keep)]:
        blocks = []
        for b in messages[i].content:
            if isinstance(b, ToolResult) and b.content != CLEARED:
                b = replace(b, content=CLEARED)
                cleared += 1
            blocks.append(b)
        messages[i] = Message(messages[i].role, tuple(blocks))
    return cleared


def workspace_tools(files: dict[str, str]) -> list[FunctionTool]:
    """A workspace of text files, the lead's memory outside its context."""

    @function_tool(
        "write_file",
        "Create or overwrite a file in your workspace.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
    )
    def write_file(path: str, content: str) -> str:
        files[path.strip()] = content
        return f"Wrote {path} ({len(content.splitlines())} lines)."

    @function_tool("read_file", "Read a file of your workspace.", {"path": {"type": "string"}})
    def read_file(path: str) -> str:
        if path.strip() not in files:
            raise ValueError(f"no file {path!r}; files: {', '.join(sorted(files)) or 'none'}")
        return files[path.strip()]

    @function_tool(
        "edit_file",
        "Replace one exact piece of text in a file of your workspace.",
        {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
    )
    def edit_file(path: str, old: str, new: str) -> str:
        text = read_file.fn(path)
        if text.count(old) != 1:
            raise ValueError(f"the old text occurs {text.count(old)} times in {path}, need once")
        files[path.strip()] = text.replace(old, new)
        return f"Edited {path}."

    return [write_file, read_file, edit_file]


def run_loop(client: LLMClient, queue: tuple[Task, ...], customer: Customer) -> QueueRun:
    """The designed agent of lesson 04.1 with the whole queue in one context."""
    backend = queue_backend(customer, queue)
    result = run_tool_loop(
        client,
        [Message.user(queue_prompt(queue))],
        [*support_tools(backend), skill_tool(customer)],
        system=system_prompt(customer, "skills"),
        max_steps=STEPS_PER_TICKET * len(queue) + 4,
        max_tokens=MAX_TOKENS,
    )
    verdicts, stray = verify_queue(queue, backend)
    return QueueRun(
        queue, "loop", verdicts, result.responses, [], result.tool_trace, result.stopped_by, stray
    )


def run_deep(
    client: LLMClient,
    queue: tuple[Task, ...],
    customer: Customer,
    *,
    compact_at: int = COMPACT_AT,
    keep: int = KEEP_RESULTS,
    worker: LLMClient | None = None,
) -> QueueRun:
    """A lead with a plan file and a workspace hands every ticket to a worker. ``worker`` runs
    the workers on another model than the lead's."""
    backend = queue_backend(customer, queue)
    files: dict[str, str] = {}
    workers: list[Response] = []
    worker_runs: list[tuple[int, int]] = []
    responses: list[Response] = []
    delegated = 0
    worker_tools = [*support_tools(backend), skill_tool(customer)]
    worker_system = system_prompt(customer, "skills")

    @function_tool(
        "delegate",
        "Hand one ticket to a worker with a fresh context, the systems and the workflows. Pass "
        "the ticket's request as the queue states it. Returns the worker's report.",
        {"request": {"type": "string"}},
    )
    def delegate(request: str) -> str:
        nonlocal delegated
        delegated += 1
        run = run_tool_loop(
            worker or client,
            [Message.user(request)],
            worker_tools,
            system=worker_system,
            max_steps=MAX_STEPS,
            max_tokens=1024,
        )
        workers.extend(run.responses)
        worker_runs.append((len(responses) - 1, len(run.responses)))
        return run.final_text or "The worker stopped without a report."

    tools = [*workspace_tools(files), delegate]
    registry = {t.name: t for t in tools}
    schemas = [t.tool for t in tools]
    system = LEAD_SYSTEM.format(company=customer.name, now=now_line())
    messages = [Message.user(queue_prompt(queue))]
    compactions = 0
    stopped_by = "max_steps"
    for _ in range(LEAD_STEPS_PER_TICKET * len(queue) + 4):
        resp = client.complete(messages, system=system, tools=schemas, max_tokens=MAX_TOKENS)
        responses.append(resp)
        messages.append(resp.as_message())
        if resp.stop_reason != "tool_use":
            stopped_by = resp.stop_reason
            break
        messages.append(Message("user", tuple(execute(c, registry) for c in resp.tool_calls)))
        if resp.usage.prompt_tokens > compact_at and clear_old_results(messages, keep):
            compactions += 1
    verdicts, stray = verify_queue(queue, backend)
    trace = [(c.name, c.arguments) for r in responses for c in r.tool_calls]
    return QueueRun(
        queue,
        "deep",
        verdicts,
        responses,
        workers,
        trace,
        stopped_by,
        stray,
        compactions,
        delegated,
        dict(files),
        worker_runs,
    )


def run_queue(client: LLMClient, queue: tuple[Task, ...], customer: Customer, design: str):
    if design == "loop":
        return run_loop(client, queue, customer)
    if design == "deep":
        return run_deep(client, queue, customer)
    raise ValueError(f"unknown design {design!r}, allowed: {DESIGNS}")
