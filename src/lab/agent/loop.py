"""The agent: the tool loop of chapter 01, run against the backend, and judged by the verifier.

An agent run is one task, one fresh backend, one model and one design of the agent (a
``variant``). The loop is unchanged from chapter 01; what changes between variants is what the
model sees: which tools, which instructions, and how much of the customer's knowledge sits in the
context before the first step.

| Variant | Tools | Knowledge of the workflows |
|---|---|---|
| ``skills`` | designed tools, ``load_skill`` | skill names in the prompt, bodies on demand |
| ``raw`` | the REST API as one tool, ``load_skill`` | the same |
| ``static`` | designed tools | every skill and every customer document in the prompt |
| ``subagent`` | designed tools, ``consult`` | a subagent with skills and search answers questions |
| ``shell`` | one command-line tool over the designed tools | skill names in the prompt, bodies as a command |
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from lab.agent.backend import Backend
from lab.agent.tasks import Task, Verdict, verify
from lab.agent.tools import (
    now_line,
    raw_api_tool,
    shell_tool,
    skill_index,
    skill_tool,
    skills,
    support_tools,
)
from lab.clients.base import LLMClient, Message, Response, Usage
from lab.clients.tools import FunctionTool, function_tool, run_tool_loop
from lab.customer import Customer

VARIANTS = ("skills", "raw", "static", "subagent", "shell")
MAX_STEPS = 12
SUB_STEPS = 4

BASE = (
    "You are the operations agent of the support team of {company}. {now} You handle one ticket "
    "at a time with your tools. Your writes change the company's real systems: act only as the "
    "workflows allow, and never do the same thing twice. When the ticket is handled, reply with "
    "one sentence that says what you did."
)
SKILLS_HINT = "\n\nBefore you act on a workflow, load its skill. Skills:\n{index}"
STATIC_HINT = "\n\nThe workflows:\n\n{skills}\n\nThe company's documents:\n\n{documents}"
SHELL_HINT = (
    "\n\nBefore you act on a workflow, read its skill with the command skill NAME. Skills:\n{index}"
)
SUBAGENT_HINT = (
    "\n\nYou do not know the workflows yourself. Before you act, ask the consult tool what the "
    "workflow demands; it knows the skills and the company's documents."
)
SUB_SYSTEM = (
    "You answer questions of {company}'s operations agent about workflows and policies. Load the "
    "skill that fits, search the documents if needed, and answer in at most three sentences."
)


@dataclass
class AgentRun:
    task: Task
    variant: str
    verdict: Verdict
    responses: list[Response]  # the main agent's
    sub_responses: list[Response] = field(default_factory=list)
    tool_trace: list[tuple[str, dict]] = field(default_factory=list)
    stopped_by: str = "end_turn"
    messages: list[Message] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.verdict.passed

    @property
    def steps(self) -> int:
        return len(self.responses)

    @property
    def usage(self) -> Usage:
        total = Usage()
        for r in self.responses:
            total = total + r.usage
        return total

    @property
    def total_usage(self) -> Usage:
        total = self.usage
        for r in self.sub_responses:
            total = total + r.usage
        return total

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in [*self.responses, *self.sub_responses])

    @property
    def peak_prompt_tokens(self) -> int:
        """The longest context the main agent had to read in one request."""
        return max((r.usage.prompt_tokens for r in self.responses), default=0)


def documents_text(customer: Customer) -> str:
    return "\n\n".join(d.text for d in customer.documents)


def system_prompt(customer: Customer, variant: str) -> str:
    base = BASE.format(company=customer.name, now=now_line())
    if variant in ("skills", "raw"):
        return base + SKILLS_HINT.format(index=skill_index())
    if variant == "static":
        bodies = "\n\n".join(skills(customer).values())
        return base + STATIC_HINT.format(skills=bodies, documents=documents_text(customer))
    if variant == "subagent":
        return base + SUBAGENT_HINT
    if variant == "shell":
        return base + SHELL_HINT.format(index=skill_index())
    raise ValueError(f"unknown variant {variant!r}, allowed: {VARIANTS}")


def consult_tool(
    client: LLMClient,
    customer: Customer,
    extra: Sequence[FunctionTool],
    log: list[Response],
) -> FunctionTool:
    """A subagent behind a tool: a fresh context with the skills (and ``extra`` tools), whose
    final answer is all the main agent sees. Its responses are appended to ``log``."""
    tools = [skill_tool(customer), *extra]
    system = SUB_SYSTEM.format(company=customer.name)

    @function_tool(
        "consult",
        "Ask a colleague who knows the workflows, policies and documents. One question per call.",
        {"question": {"type": "string"}},
    )
    def consult(question: str) -> str:
        result = run_tool_loop(
            client, [Message.user(question)], tools, system=system, max_steps=SUB_STEPS
        )
        log.extend(result.responses)
        return result.final_text or "No answer."

    return consult


def agent_tools(
    variant: str,
    backend: Backend,
    customer: Customer,
    client: LLMClient,
    sub_log: list[Response],
    sub_tools: Sequence[FunctionTool] = (),
) -> list[FunctionTool]:
    if variant == "skills":
        return [*support_tools(backend), skill_tool(customer)]
    if variant == "raw":
        return [raw_api_tool(backend), skill_tool(customer)]
    if variant == "static":
        return support_tools(backend)
    if variant == "subagent":
        return [*support_tools(backend), consult_tool(client, customer, sub_tools, sub_log)]
    if variant == "shell":
        return [shell_tool(backend, customer)]
    raise ValueError(f"unknown variant {variant!r}, allowed: {VARIANTS}")


def run_agent(
    client: LLMClient,
    task: Task,
    customer: Customer,
    variant: str = "skills",
    *,
    sub_tools: Sequence[FunctionTool] = (),
    tools: Callable[[Backend], list[FunctionTool]] | None = None,
    system: str | None = None,
    max_steps: int = MAX_STEPS,
) -> AgentRun:
    """Run one task on a fresh backend and verify the state it leaves behind.

    ``tools`` and ``system`` replace the variant's, for agents with another interface (the legacy
    portal of lesson 04.6).
    """
    backend = task.backend(customer)
    sub_log: list[Response] = []
    tool_list = (
        tools(backend)
        if tools
        else agent_tools(variant, backend, customer, client, sub_log, sub_tools)
    )
    result = run_tool_loop(
        client,
        [Message.user(task.prompt)],
        tool_list,
        system=system or system_prompt(customer, variant),
        max_steps=max_steps,
        max_tokens=1024,
    )
    return AgentRun(
        task,
        variant,
        verify(task, backend),
        result.responses,
        sub_log,
        result.tool_trace,
        result.stopped_by,
        result.messages,
    )
