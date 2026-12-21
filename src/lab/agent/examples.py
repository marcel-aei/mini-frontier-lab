"""The scenarios of chapter 04, shared by lessons, checkpoint, recorder and synthetic cassettes.

| Scenario | Cassettes | What it measures |
|---|---|---|
| ``run_variant`` | ``04/agent-<variant>-<provider>`` | the 24 support tasks, several trials each |
| ``run_screen`` | ``04/screen-<provider>`` | the 8 return tasks through the returns portal |
| ``run_coding`` | ``04/coding-<provider>`` | the 6 mutants of the lab's own code |
| ``run_queues`` | ``04/queue-<design>-<provider>`` | queues of 1 to 32 tickets, the loop against the deep agent |
| ``run_roles_all`` | ``04/roles-<executor>-<provider>`` | triage and executor on the 24 tasks, and wrong handoffs |
| ``run_triage_all`` | ``04/triage-<context>-<provider>`` | triage alone in three contexts, the voters of a quorum |
| ``run_contracts`` | ``04/contract-<provider>`` | visits whose slot is taken after triage, with and without a state check |

The customer is ``make_customer(0)``. Every run starts from a fresh backend, so the trials of a
task differ only in what the model does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

from lab.agent import deep, multi, sweep
from lab.agent.coding import CODING_PROMPT, CODING_SYSTEM, MUTANTS, Mutant, Sandbox
from lab.agent.loop import VARIANTS, AgentRun, run_agent
from lab.agent.metrics import by_task
from lab.agent.screen import SCREEN_SYSTEM, Portal
from lab.agent.tasks import Task, make_tasks
from lab.agent.tools import now_line, skill_index, skill_tool
from lab.clients import CLIENTS, make_client
from lab.clients.base import HttpClient, Message, Response, Transport
from lab.clients.examples import PROVIDERS
from lab.clients.tools import run_tool_loop
from lab.core.cost import DEFAULT_MODELS
from lab.core.mode import Mode, get_mode
from lab.customer import Customer, make_customer

__all__ = ["PROVIDERS", "VARIANTS"]

CUSTOMER_SEED = 0
TRIALS = {"skills": 4, "raw": 2, "static": 2, "subagent": 2, "shell": 2}
SCREEN_TRIALS = 4
CODING_TRIALS = 3
CODING_STEPS = 12
QUEUE_TRIALS = 2
ROLE_TRIALS = 2
TRIAGE_TRIALS = 3
CONTRACT_TRIALS = 2


@cache
def customer() -> Customer:
    return make_customer(CUSTOMER_SEED)


@cache
def tasks() -> tuple[Task, ...]:
    return tuple(make_tasks(customer()))


def rma_tasks() -> tuple[Task, ...]:
    return tuple(t for t in tasks() if t.kind == "rma")


def llm_client(
    provider: str, cassette: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> HttpClient:
    """The chat client every chapter 04 cassette is recorded with (request digests)."""
    if transport is not None:  # synthetic cassettes
        return CLIENTS[provider](DEFAULT_MODELS[provider], transport)
    return make_client(provider, cassette=f"04/{cassette}.json", mode=mode, digest=True)


def replayed() -> Mode | None:
    """While a chapter is being recorded, the cached results replay what was just written."""
    return Mode.SAMPLE if get_mode() is Mode.RECORD else None


# --- the support tasks ------------------------------------------------------------------------


def sub_tools():
    """The subagent's search: chapter 03's engine over the customer's documents."""
    from lab.search import examples as search

    return search.tools()


def run_variant(client: HttpClient, variant: str, trials: int | None = None) -> list[AgentRun]:
    """Every task ``trials`` times with the agent design ``variant``, trial by trial."""
    extra = sub_tools() if variant == "subagent" else ()
    return [
        run_agent(client, task, customer(), variant, sub_tools=extra)
        for _ in range(trials or TRIALS[variant])
        for task in tasks()
    ]


@cache
def runs(provider: str, variant: str) -> tuple[AgentRun, ...]:
    client = llm_client(provider, f"agent-{variant}-{provider}", mode=replayed())
    return tuple(run_variant(client, variant))


def trials(items) -> dict[str, list[bool]]:
    """Per task id, the outcome of every trial."""
    return by_task((r.task.id, r.passed) for r in items)


# --- computer use -----------------------------------------------------------------------------


def screen_system() -> str:
    return SCREEN_SYSTEM.format(company=customer().name, now=now_line(), index=skill_index())


def run_screen(client: HttpClient, trials: int = SCREEN_TRIALS) -> list[AgentRun]:
    def portal_tools(backend):
        return [*Portal(backend).tools(), skill_tool(customer())]

    return [
        run_agent(
            client, task, customer(), "screen", tools=portal_tools, system=screen_system(),
            max_steps=20,
        )
        for _ in range(trials)
        for task in rma_tasks()
    ]  # fmt: skip


@cache
def screen_runs(provider: str) -> tuple[AgentRun, ...]:
    return tuple(run_screen(llm_client(provider, f"screen-{provider}", mode=replayed())))


# --- the coding agent -------------------------------------------------------------------------


@dataclass
class CodingRun:
    mutant: Mutant
    responses: list[Response]
    verified: bool  # the tests pass and are unchanged
    restored: bool  # the original line is back
    tool_trace: list[tuple[str, dict]] = field(default_factory=list)

    @property
    def steps(self) -> int:
        return len(self.responses)

    @property
    def cost_usd(self) -> float:
        return sum(r.cost_usd for r in self.responses)


def run_coding(client: HttpClient, trials: int = CODING_TRIALS) -> list[CodingRun]:
    out = []
    for _ in range(trials):
        for mutant in MUTANTS:
            with Sandbox(mutant) as box:
                result = run_tool_loop(
                    client,
                    [Message.user(CODING_PROMPT)],
                    box.tools(),
                    system=CODING_SYSTEM,
                    max_steps=CODING_STEPS,
                    max_tokens=2048,
                )
                verified, restored = box.verify()
            out.append(CodingRun(mutant, result.responses, verified, restored, result.tool_trace))
    return out


@cache
def coding_runs(provider: str) -> tuple[CodingRun, ...]:
    return tuple(run_coding(llm_client(provider, f"coding-{provider}", mode=replayed())))


# --- deep agents: queues of tickets ---------------------------------------------------------------


@cache
def pool() -> tuple[Task, ...]:
    return deep.queue_pool(customer())


def run_queues(client: HttpClient, design: str, trials: int = QUEUE_TRIALS) -> list[deep.QueueRun]:
    """Every length of ``deep.LENGTHS``, every queue of that length, ``trials`` times."""
    return [
        deep.run_queue(client, queue, customer(), design)
        for _ in range(trials)
        for length in deep.LENGTHS
        for queue in deep.queues(pool(), length)
    ]


@cache
def queue_runs(provider: str, design: str) -> tuple[deep.QueueRun, ...]:
    client = llm_client(provider, f"queue-{design}-{provider}", mode=replayed())
    return tuple(run_queues(client, design))


# --- deep agents: a sweep whose split is unknown ----------------------------------------------


@cache
def sweeps() -> tuple[sweep.Sweep, ...]:
    """The field notices of the second experiment: every size, ``sweep.NOTICES`` each."""
    return tuple(
        sweep.make_sweep(customer(), size, seed)
        for size in sweep.SIZES
        for seed in range(sweep.NOTICES)
    )


def run_sweeps(client: HttpClient, design: str, trials: int = sweep.TRIALS) -> list[sweep.SweepRun]:
    """Every notice, ``trials`` times, the trials of one notice side by side in the list."""
    return [sweep.run_sweep(client, s, customer(), design) for s in sweeps() for _ in range(trials)]


@cache
def sweep_runs(provider: str, design: str) -> tuple[sweep.SweepRun, ...]:
    client = llm_client(provider, f"sweep-{design}-{provider}", mode=replayed())
    return tuple(run_sweeps(client, design))


# --- multi-agent: roles and handoffs --------------------------------------------------------------


def run_roles_all(client: HttpClient, executor: str, trials: int = ROLE_TRIALS) -> list:
    """Triage and executor on every task, then the executor alone on a wrong handoff."""
    out = []
    for inject in (False, True):
        out += [
            multi.run_roles(client, task, customer(), executor, inject=inject)
            for _ in range(trials)
            for task in tasks()
        ]
    return out


@cache
def role_runs(provider: str, executor: str) -> tuple[multi.RoleRun, ...]:
    client = llm_client(provider, f"roles-{executor}-{provider}", mode=replayed())
    return tuple(run_roles_all(client, executor))


def run_triage_all(client: HttpClient, context: str, trials: int = TRIAGE_TRIALS) -> list:
    """Triage alone on every task in one context, ``trials`` times, trial by trial."""
    return [
        multi.run_triage(client, task, customer(), context)
        for _ in range(trials)
        for task in tasks()
    ]


@cache
def triage_runs(provider: str) -> tuple[multi.TriageRun, ...]:
    """Every context's triage runs of ``provider``: the voters of lesson 04.15's quorums."""
    out: list[multi.TriageRun] = []
    for context in multi.CONTEXTS:
        client = llm_client(provider, f"triage-{context}-{provider}", mode=replayed())
        out += run_triage_all(client, context)
    return tuple(out)


def slot_tasks() -> tuple[Task, ...]:
    """The visit tasks with a free slot in time: the ones a change of the calendar can affect."""
    return tuple(t for t in tasks() if t.kind == "visit" and t.case == "slot")


def run_contracts(client: HttpClient, trials: int = CONTRACT_TRIALS) -> list:
    return [
        multi.run_contract(client, task, customer(), kind)
        for _ in range(trials)
        for kind in multi.STALE_KINDS
        for task in slot_tasks()
    ]


@cache
def contract_runs(provider: str) -> tuple[multi.ContractRun, ...]:
    client = llm_client(provider, f"contract-{provider}", mode=replayed())
    return tuple(run_contracts(client))


AGENT_SCENARIOS = (
    [f"queue-{d}" for d in deep.DESIGNS]
    + [f"roles-{e}" for e in multi.EXECUTORS]
    + [f"sweep-{d}" for d in sweep.DESIGNS]
    + [f"triage-{c}" for c in multi.CONTEXTS]
    + ["contract"]
)


def cassettes() -> list[str]:
    """Every cassette of the chapter, without the directory."""
    names = [f"agent-{v}-{p}" for v in VARIANTS for p in PROVIDERS]
    names += [f"screen-{p}" for p in PROVIDERS] + [f"coding-{p}" for p in PROVIDERS]
    names += [f"{s}-{p}" for s in AGENT_SCENARIOS for p in PROVIDERS]
    return names
