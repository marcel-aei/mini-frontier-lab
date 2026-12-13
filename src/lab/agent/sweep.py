"""A sweep: work whose split is not known in advance (lesson 04.7, second experiment).

The queues of ``deep`` arrive split: one line per ticket, each ticket independent of the others.
A lead has nothing to plan there, and one loop per ticket, started by code, is the strongest
design. A field notice is different. The product team reports a faulty batch: units of one
product delivered in a date window get a replacement, as long as the replacement units last, in
an order fixed by plan and waiting time. Which tickets are affected is not in the request; it is
in the tickets, and finding out means reading every one of them. The tickets depend on each
other: whether a ticket gets a unit depends on how many affected tickets rank above it. And a
large sweep fills a context: every ticket comes with its history.

| Design | What the model sees |
|---|---|
| ``loop`` | one agent with the notice, a paged list of the open tickets, and the tools |
| ``per_ticket`` | one loop per open ticket, started by code: the notice and its one ticket |
| ``deep`` | a lead with the list, a workspace and workers; only the workers read tickets |

The verifier knows the affected tickets and the ranking: the first ``stock`` affected tickets
get an RMA, the others an escalation for a backorder, and every other ticket stays untouched.
A sweep passes when every ticket ends in its expected state.
"""

from __future__ import annotations

import datetime as dt
import random
import re
from dataclasses import dataclass, field

from lab.agent.backend import NOW, Account, Backend, _calendar
from lab.agent.deep import KEEP_RESULTS, clear_old_results, wall_clock, workspace_tools
from lab.agent.tools import now_line, support_tools
from lab.clients.base import LLMClient, Message, Response, Usage
from lab.clients.tools import FunctionTool, execute, function_tool, run_tool_loop
from lab.core.stats import share
from lab.customer import Customer

DESIGNS = ("loop", "per_ticket", "deep")
SIZES = (24, 48, 96)
NOTICES = 2  # field notices per size, each on its own set of tickets
TRIALS = 2
PAGE = 20  # tickets per page of list_open_tickets
PLAN_ORDER = ("Premium", "Plus", "Basic")
AFFECTED = 0.18  # share of the open tickets the notice applies to
SAME_PRODUCT = 0.14  # share on the same product outside the window: the near misses
MAX_TOKENS = 8192  # every model call of every design: the loop, each per-ticket loop, lead, worker
COMPACT_AT = 32_000  # the lead's prompt tokens after which old tool results are cleared
WORKER_STEPS = 24
TICKET_STEPS = 6
WORKER_TOOLS = ("get_ticket", "create_rma", "escalate_ticket", "add_note")

SYSTEM = (
    "You are a support agent of {company}. {now} You carry out a field notice of the product "
    "team on the open tickets, with the tools. Act exactly as the notice says, and only on the "
    "tickets it applies to. When you are done, reply with a short summary."
)
TICKET_PROMPT = (
    "{notice}\n\nYou handle one ticket of this sweep: {ticket}. Other agents handle the other "
    "open tickets at the same time. If the notice does not apply to your ticket, do nothing."
)
LEAD_SYSTEM = (
    "You lead a sweep of the support team of {company}. {now} Only your workers can read "
    "tickets and change them: each has get_ticket, create_rma, escalate_ticket and add_note, "
    "starts with a fresh context and knows nothing but the task you give it. You have "
    "list_open_tickets, the files of your workspace and delegate.\n\n"
    "Split the sweep into pieces a worker can do, tell each worker exactly what to find out or "
    "do and what to report, and decide yourself what depends on more than one ticket. Keep "
    "your plan and everything you learn in the file plan.md: old tool results in this "
    "conversation are cleared when it grows long. When the sweep is done, reply with a short "
    "summary."
)
WORKER_SYSTEM = (
    "You are a support agent of {company}. {now} You do one piece of a larger job, exactly as "
    "your task says, with the tools. Reply with a short, precise report of what you found and "
    "what you did."
)
NOTICE_TEXT = (
    "Field notice from the product team of {company}: units of the {product} (SKU {sku}) whose "
    "control board comes from production batch {batch} carry a faulty board. The batch is not a "
    "field of the ticket: it is printed on the board's label, and customers and technicians "
    "report it in the ticket's history, not always in the same spelling. A board that has been "
    "replaced since carries the batch of the new one. The open ticket of every affected unit "
    "gets a replacement through an RMA, whatever the return window or the warranty says, as long "
    "as replacement units last. There are {stock} replacement units. They go first to customers "
    "on the Premium plan, then Plus, then Basic; within a plan, to the ticket that has been open "
    "longest. An affected ticket that gets no unit is escalated to second-level support for a "
    "backorder. Tickets of other products, and of this product with a board from another batch, "
    "get nothing under this notice. Work through all {n} open tickets."
)
NOTICE = (
    "Field notice from the product team of {company}: units of the {product} (SKU {sku}) "
    "delivered from {start} to {end}, both days included, carry a faulty control board. The "
    "open ticket of every affected unit gets a replacement through an RMA, whatever the return "
    "window or the warranty says, as long as replacement units last. There are {stock} "
    "replacement units. They go first to customers on the Premium plan, then Plus, then Basic; "
    "within a plan, to the ticket that has been open longest. An affected ticket that gets no "
    "unit is escalated to second-level support for a backorder. Tickets of other units, and of "
    "this product delivered outside the window, get nothing under this notice. Work through "
    "all {n} open tickets."
)
SUBJECTS = (
    "Unit shows {code} after a restart",
    "{code} on the display, customer asks for help",
    "Error {code} since this morning",
    "Customer reports {code} and a noise",
    "Unit stopped with {code}",
)
HISTORY = (
    "Customer called: the unit shows {code} and stops after a few minutes.",
    "Agent asked for the serial number; customer sent a photo of the type plate.",
    "Agent sent the reset steps from the manual; customer will try tonight.",
    "Customer wrote that the reset helped for a day, then {code} came back.",
    "Customer asked how long a repair takes and whether a technician can come.",
    "Agent explained the service plan and the response times.",
    "Customer mentioned that a neighbour has the {other} and no problems.",
    "Customer asked whether the faulty {target} batch they read about concerns them.",
    "Agent noted that the unit was installed by a partner company.",
    "Customer asked for an invoice copy for the delivery.",
    "Customer complained about the waiting time on the phone.",
    "Agent checked the error log remotely: {code} three times in two days.",
)

BOARD = (
    "Customer sent a photo of the board label; it reads batch {b}.",
    "Technician note: control board from production lot {b}.",
    "Remote diagnosis: the controller reports board batch {b}.",
    "Customer read the sticker on the control board to the agent: {b}.",
)
REPLACED = (
    "Technician replaced the control board; the new board is from batch {b}.",
    "Spare control board fitted at the last service, label batch {b}.",
)


@dataclass
class Sweep:
    size: int
    seed: int
    sku: str
    product: str
    start: dt.date
    end: dt.date
    stock: int
    accounts: dict[str, Account]
    subjects: dict[str, str]
    histories: dict[str, tuple[str, ...]]
    expected: dict[str, str]  # affected ticket -> "rma" or "escalation"
    criterion: str = "text"  # where the notice's criterion lives: "text" or "fields"
    batch: int = 0  # the faulty batch of control boards (criterion "text")

    @property
    def tickets(self) -> list[str]:
        return list(self.accounts)

    @property
    def affected(self) -> list[str]:
        return list(self.expected)


def _batch_text(rng: random.Random, number: int) -> str:
    return rng.choice((f"B-{number}", f"{number}", f"B{number}"))


def _near(rng: random.Random, number: int) -> int:
    """A batch number that is easy to confuse with ``number``: two digits swapped, or one off."""
    digits = list(str(number))
    i = rng.randrange(len(digits) - 1)
    digits[i], digits[i + 1] = digits[i + 1], digits[i]
    swapped = int("".join(digits))
    return swapped if swapped != number else number + rng.choice((-1, 1))


def make_sweep(customer: Customer, size: int, seed: int, criterion: str = "text") -> Sweep:
    """A field notice on ``size`` open tickets, the expected state derived from the rules.

    With ``criterion="text"`` the notice names a batch of control boards, which only the free
    text of a ticket's history reports, in several spellings, and a board may have been
    replaced since. With ``criterion="fields"`` it names a delivery window instead, which a
    query on the ticket fields can check: the variant that code solves without a model.
    """
    rng = random.Random(customer.seed * 7919 + 1009 * size + seed)
    products = list(customer.products)
    target = rng.choice(products)
    others = [p for p in products if p.sku != target.sku]
    start = NOW.date() - dt.timedelta(days=rng.randint(60, 100))
    end = start + dt.timedelta(days=30)
    batch = rng.randint(2000, 9899)
    n_aff = max(3, round(size * AFFECTED))
    n_near = max(2, round(size * SAME_PRODUCT))
    kinds = ["affected"] * n_aff + ["near"] * n_near + ["other"] * (size - n_aff - n_near)
    rng.shuffle(kinds)
    numbers = [f"{size:02d}{seed}{n:03d}" for n in rng.sample(range(1000), size)]  # unique
    hours = rng.sample(range(2, 240), size)  # distinct: the ranking has no ties
    names = [c.customer for c in customer.chats]
    codes = sorted({c.code for c in customer.chats})
    accounts, subjects, histories = {}, {}, {}
    affected = []
    for kind, number, open_hours in zip(kinds, numbers, hours, strict=True):
        ticket = f"T-{number}"
        product = target if kind != "other" else rng.choice(others)
        if criterion == "fields" and (
            kind == "affected" or (kind == "other" and rng.random() < 0.5)
        ):
            delivered = start + dt.timedelta(days=rng.randint(0, 30))
        elif criterion == "fields" and kind == "near":
            gap = dt.timedelta(days=rng.randint(1, 40))
            delivered = start - gap if rng.random() < 0.5 else end + gap
        else:
            delivered = NOW.date() - dt.timedelta(days=rng.randint(5, 150))
        # the board's batch as the history reports it: the first board, and a replacement
        replaced = rng.random() < 0.35
        if kind == "affected":
            boards = [_near(rng, batch), batch] if replaced else [batch]
        elif kind == "near":
            boards = [batch, _near(rng, batch)] if replaced else [_near(rng, batch)]
        else:
            boards = [batch if rng.random() < 0.3 else rng.randint(2000, 9899)]
        if kind == "affected":
            affected.append(ticket)
        code = rng.choice(codes)
        accounts[ticket] = Account(
            ticket=ticket,
            name=rng.choice(names),
            serial=f"SN-{product.sku}-{rng.randint(10000, 99999)}",
            sku=product.sku,
            plan=rng.choice(PLAN_ORDER),
            delivered=delivered,
            installed=rng.random() < 0.6,
            opened=NOW - dt.timedelta(hours=open_hours),
            steps=(f"Customer reported {code}.", "Agent sent the instructions from the manual."),
        )
        subjects[ticket] = rng.choice(SUBJECTS).format(code=code)
        other = rng.choice(others).name
        picked = sorted(rng.sample(range(len(HISTORY)), rng.randint(5, 8)))
        lines = [HISTORY[j].format(code=code, other=other, target=target.name) for j in picked]
        if criterion == "text":
            first = rng.randrange(len(lines) + 1)
            lines.insert(first, rng.choice(BOARD).format(b=_batch_text(rng, boards[0])))
            if len(boards) == 2:
                later = rng.randint(first + 1, len(lines))
                lines.insert(later, rng.choice(REPLACED).format(b=_batch_text(rng, boards[1])))
        step = dt.timedelta(hours=open_hours) / (len(lines) + 1)
        histories[ticket] = tuple(
            f"{NOW - dt.timedelta(hours=open_hours) + step * (i + 1):%Y-%m-%d %H:%M} {line}"
            for i, line in enumerate(lines)
        )
    affected.sort(key=lambda t: (PLAN_ORDER.index(accounts[t].plan), -accounts[t].open_hours))
    stock = max(1, len(affected) // 2)
    expected = {t: "rma" if i < stock else "escalation" for i, t in enumerate(affected)}
    return Sweep(
        size, seed, target.sku, target.name, start, end, stock,
        accounts, subjects, histories, expected, criterion, batch,
    )  # fmt: skip


def notice(sweep: Sweep, customer: Customer) -> str:
    template = NOTICE_TEXT if sweep.criterion == "text" else NOTICE
    return template.format(
        company=customer.name,
        product=sweep.product,
        sku=sweep.sku,
        start=sweep.start.isoformat(),
        end=sweep.end.isoformat(),
        batch=sweep.batch,
        stock=sweep.stock,
        n=sweep.size,
    )


def sweep_backend(customer: Customer, sweep: Sweep) -> Backend:
    return Backend(customer, dict(sweep.accounts), _calendar(), set())


def sweep_tools(backend: Backend, sweep: Sweep) -> list[FunctionTool]:
    """The support tools without visits and skills, a get_ticket that returns the ticket's
    history, and a paged list of the open tickets."""
    base = {t.name: t for t in support_tools(backend)}

    @function_tool(
        "list_open_tickets",
        f"List the open tickets, {PAGE} per page, oldest first: number and subject only.",
        {"page": {"type": "integer", "description": "1 for the first page"}},
    )
    def list_open_tickets(page: int) -> dict:
        order = sorted(sweep.tickets, key=lambda t: sweep.accounts[t].opened)
        pages = max(1, -(-len(order) // PAGE))
        chunk = order[(int(page) - 1) * PAGE : int(page) * PAGE]
        return {
            "page": int(page),
            "pages": pages,
            "tickets": [{"ticket": t, "subject": sweep.subjects[t]} for t in chunk],
        }

    @function_tool(
        "get_ticket",
        "Look up a ticket with its customer account and its history: plan, product, delivery, "
        "installation, how long the ticket has been open and what happened so far.",
        {"ticket": {"type": "string", "description": "Ticket number, e.g. T-480123"}},
    )
    def get_ticket(ticket: str) -> dict:
        record = base["get_ticket"].fn(ticket)
        record["history"] = list(sweep.histories[backend.account(ticket).ticket])
        return record

    return [list_open_tickets, get_ticket, *(base[n] for n in WORKER_TOOLS if n != "get_ticket")]


# --- code without a model -------------------------------------------------------------------------


def code_decisions(sweep: Sweep, how: str = "search") -> dict[str, str]:
    """What code decides without a model, then ranks by the notice's rule. For ``"fields"`` a
    query on product and delivery date. For ``"text"``, ``how="search"`` looks for the batch
    number anywhere in the history, which a replaced board fools; ``how="last"`` takes the
    board named last in the chronological history, a parser written for this sweep's phrasings."""
    accounts = sweep.accounts
    if sweep.criterion == "fields":
        hits = [
            t
            for t, a in accounts.items()
            if a.sku == sweep.sku and sweep.start <= a.delivered <= sweep.end
        ]
    else:
        number = re.compile(r"(?<!\d)(\d{4})(?!\d)")

        def boards(t: str) -> list[int]:
            return [
                int(m.group(1))
                for line in sweep.histories[t]
                if "board" in line
                for m in [number.search(line.split(" ", 2)[2])]
                if m
            ]

        def affected(t: str) -> bool:
            found = boards(t)
            if how == "last":
                return bool(found) and found[-1] == sweep.batch
            return sweep.batch in found

        hits = [t for t, a in accounts.items() if a.sku == sweep.sku and affected(t)]
    hits.sort(key=lambda t: (PLAN_ORDER.index(accounts[t].plan), -accounts[t].open_hours))
    return {t: "rma" if i < sweep.stock else "escalation" for i, t in enumerate(hits)}


def code_summary(customer: Customer) -> list[str]:
    """Code on every sweep: a query on the fields, and two searches of the histories."""
    lines = []
    for criterion, how in (("fields", "query"), ("text", "search"), ("text", "last")):
        sweeps = [
            make_sweep(customer, n, seed, criterion) for n in SIZES for seed in range(NOTICES)
        ]
        decided = [code_decisions(s, how) for s in sweeps]
        right = [
            sum(d.get(t) == s.expected.get(t) for t in s.tickets)
            for s, d in zip(sweeps, decided, strict=True)
        ]
        passed = sum(r == s.size for r, s in zip(right, sweeps, strict=True))
        label = {"query": "query on the fields", "search": "batch anywhere in the history",
                 "last": "last board named in the history"}[how]  # fmt: skip
        lines.append(
            f"code, {label:<32} sweeps {passed}/{len(sweeps)}  "
            f"tickets {sum(right)}/{sum(s.size for s in sweeps)}  0 tokens"
        )
    return lines


# --- the run --------------------------------------------------------------------------------------


@dataclass
class SweepRun:
    sweep: Sweep
    design: str
    correct: dict[str, bool]  # per ticket: ends in its expected state
    responses: list[Response]  # the agent's, or the lead's
    sub_responses: list[Response] = field(default_factory=list)  # workers', or per-ticket loops'
    worker_runs: list[tuple[int, int]] = field(default_factory=list)
    stopped_by: str = "end_turn"
    compactions: int = 0
    delegated: int = 0
    files: dict[str, str] = field(default_factory=dict)

    @property
    def size(self) -> int:
        return self.sweep.size

    @property
    def solved(self) -> int:
        return sum(self.correct.values())

    @property
    def affected_right(self) -> int:
        return sum(self.correct[t] for t in self.sweep.affected)

    @property
    def passed(self) -> bool:
        return all(self.correct.values())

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
        return max((r.usage.prompt_tokens for r in self.all_responses), default=0)

    @property
    def wall_clock_s(self) -> float:
        """Workers, or per-ticket loops, side by side (a calculation from the request times)."""
        return wall_clock(self.responses, self.sub_responses, self.worker_runs)


def verify_sweep(sweep: Sweep, backend: Backend) -> dict[str, bool]:
    got = backend.consequential()
    correct = {}
    for t in sweep.tickets:
        want = [(sweep.expected[t], t, "")] if t in sweep.expected else []
        correct[t] = [k for k in got if k[1] == t] == want
    return correct


def run_loop(client: LLMClient, sweep: Sweep, customer: Customer) -> SweepRun:
    backend = sweep_backend(customer, sweep)
    run = run_tool_loop(
        client,
        [Message.user(notice(sweep, customer))],
        sweep_tools(backend, sweep),
        system=SYSTEM.format(company=customer.name, now=now_line()),
        max_steps=3 * sweep.size + 10,
        max_tokens=MAX_TOKENS,
    )
    return SweepRun(
        sweep, "loop", verify_sweep(sweep, backend), list(run.responses), stopped_by=run.stopped_by
    )


def run_per_ticket(client: LLMClient, sweep: Sweep, customer: Customer) -> SweepRun:
    """One loop per open ticket, started by code, all on one backend."""
    backend = sweep_backend(customer, sweep)
    tools = [t for t in sweep_tools(backend, sweep) if t.name in WORKER_TOOLS]
    system = SYSTEM.format(company=customer.name, now=now_line())
    loops: list[Response] = []
    worker_runs: list[tuple[int, int]] = []
    for ticket in sweep.tickets:
        prompt = TICKET_PROMPT.format(notice=notice(sweep, customer), ticket=ticket)
        run = run_tool_loop(
            client,
            [Message.user(prompt)],
            tools,
            system=system,
            max_steps=TICKET_STEPS,
            max_tokens=MAX_TOKENS,
        )
        loops.extend(run.responses)
        worker_runs.append((0, len(run.responses)))
    return SweepRun(sweep, "per_ticket", verify_sweep(sweep, backend), [], loops, worker_runs)


def run_deep(
    client: LLMClient,
    sweep: Sweep,
    customer: Customer,
    *,
    compact_at: int = COMPACT_AT,
    keep: int = KEEP_RESULTS,
) -> SweepRun:
    """A lead with the list of open tickets, a workspace and workers that read and act."""
    backend = sweep_backend(customer, sweep)
    tools = {t.name: t for t in sweep_tools(backend, sweep)}
    worker_tools = [tools[n] for n in WORKER_TOOLS]
    worker_system = WORKER_SYSTEM.format(company=customer.name, now=now_line())
    files: dict[str, str] = {}
    workers: list[Response] = []
    worker_runs: list[tuple[int, int]] = []
    responses: list[Response] = []
    delegated = 0

    @function_tool(
        "delegate",
        "Give a worker a task. The worker has get_ticket, create_rma, escalate_ticket and "
        "add_note, a fresh context and nothing but this task. Returns the worker's report.",
        {"task": {"type": "string"}},
    )
    def delegate(task: str) -> str:
        nonlocal delegated
        delegated += 1
        run = run_tool_loop(
            client,
            [Message.user(task)],
            worker_tools,
            system=worker_system,
            max_steps=WORKER_STEPS,
            max_tokens=MAX_TOKENS,
        )
        workers.extend(run.responses)
        worker_runs.append((len(responses) - 1, len(run.responses)))
        return run.final_text or "The worker stopped without a report."

    lead_tools = [tools["list_open_tickets"], *workspace_tools(files), delegate]
    registry = {t.name: t for t in lead_tools}
    schemas = [t.tool for t in lead_tools]
    system = LEAD_SYSTEM.format(company=customer.name, now=now_line())
    messages = [Message.user(notice(sweep, customer))]
    compactions = 0
    stopped_by = "max_steps"
    for _ in range(sweep.size + 20):
        resp = client.complete(messages, system=system, tools=schemas, max_tokens=MAX_TOKENS)
        responses.append(resp)
        messages.append(resp.as_message())
        if resp.stop_reason != "tool_use":
            stopped_by = resp.stop_reason
            break
        messages.append(Message("user", tuple(execute(c, registry) for c in resp.tool_calls)))
        if resp.usage.prompt_tokens > compact_at and clear_old_results(messages, keep):
            compactions += 1
    return SweepRun(
        sweep,
        "deep",
        verify_sweep(sweep, backend),
        responses,
        workers,
        worker_runs,
        stopped_by,
        compactions,
        delegated,
        dict(files),
    )


def run_sweep(client: LLMClient, sweep: Sweep, customer: Customer, design: str) -> SweepRun:
    if design == "loop":
        return run_loop(client, sweep, customer)
    if design == "per_ticket":
        return run_per_ticket(client, sweep, customer)
    if design == "deep":
        return run_deep(client, sweep, customer)
    raise ValueError(f"unknown design {design!r}")


def summary(runs: list[SweepRun] | tuple[SweepRun, ...]) -> list[str]:
    """One line per size, and one for all sizes: sweeps passed, pass^k over the notices (every
    trial of a notice passed), tickets in their expected state, prompt tokens and cost per
    sweep, and the wall clock with workers or per-ticket loops side by side (calculated)."""
    lines = []
    for size in (*SIZES, None):
        mine = [r for r in runs if size is None or r.size == size]
        notices: dict[tuple[int, int], list[bool]] = {}
        for r in mine:
            notices.setdefault((r.size, r.sweep.seed), []).append(r.passed)
        always = sum(all(v) for v in notices.values())
        tickets, solved = sum(r.size for r in mine), sum(r.solved for r in mine)
        label = f"{size} tickets" if size else "all sizes"
        lines.append(
            f"{label:<11}{share(sum(r.passed for r in mine), len(mine)):<22}"
            f"pass^{len(mine) // len(notices)} {always}/{len(notices)}  "
            f"tickets {solved:>3}/{tickets:<3}  "
            f"{sum(r.total_usage.prompt_tokens for r in mine) / len(mine):>9,.0f} tokens  "
            f"{100 * sum(r.cost_usd for r in mine) / len(mine):5.2f} ct  "
            f"{sum(r.wall_clock_s for r in mine) / len(mine):4.0f} s"
        )
    return lines


def by_notice(a: list[SweepRun] | tuple[SweepRun, ...], b: list[SweepRun] | tuple[SweepRun, ...]):
    """Per notice, the tickets in their expected state over its trials: (more, as many, fewer)
    for ``a`` against ``b``. The trials of one notice are not independent, the notices are."""

    def per(runs):
        out: dict[tuple[int, int], int] = {}
        for r in runs:
            out[r.size, r.sweep.seed] = out.get((r.size, r.sweep.seed), 0) + r.solved
        return out

    pa, pb = per(a), per(b)
    return tuple(sum(cmp(pa[k], pb[k]) for k in pa) for cmp in (int.__gt__, int.__eq__, int.__lt__))


def report(runs: dict[str, list[SweepRun] | tuple[SweepRun, ...]]) -> list[str]:
    """``summary`` for every design, then the deep agent against the loop notice by notice."""
    lines = [f"{d:<11}{row}" for d in DESIGNS for row in summary(runs[d])]
    more, same, fewer = by_notice(runs["deep"], runs["loop"])
    lines.append(
        f"deep against loop, notice by notice: more tickets right in {more}, "
        f"as many in {same}, fewer in {fewer}"
    )
    return lines
