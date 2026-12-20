"""Generates the synthetic cassettes for chapter 04.

The synthetic server plays an agent that knows the answer and makes mistakes on purpose. It
reads the request (task, tools, results so far), follows the plan a careful agent would follow,
and with a probability departs from it in the ways real agents do: it acts where the workflow
says no (a return after the window, an installed unit, a ticket not yet due), it does not act
where it should, it books a later slot or one outside the response time, it repeats a write.

The probability depends on the provider, on the design of the agent (the raw API and the
portal make more mistakes than the designed tools) and on a fixed difficulty per task, so that
some tasks fail again and again, as hard tasks do. All of that is an assumption of this script,
not a measurement: every cassette carries ``"synthetic": true``, and real responses replace these
files via the workflow *Record fixtures* (chapter 04). Called from
``scripts/make_synthetic_fixtures.py``.
"""

from __future__ import annotations

import datetime as dt
import itertools
import json
import random
import re
import shlex
import sys
import zlib
from collections import Counter
from functools import cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic_chapter03 import LATENCY, SyntheticChatServer  # noqa: E402

from lab.agent import examples as ex  # noqa: E402
from lab.agent import multi as mu  # noqa: E402
from lab.agent import sweep as sw  # noqa: E402
from lab.agent.backend import NOW, PLAN_KEYS  # noqa: E402
from lab.agent.coding import MUTANTS  # noqa: E402
from lab.agent.loop import SUB_SYSTEM  # noqa: E402
from lab.agent.tools import skills  # noqa: E402
from lab.clients.base import HttpRequest, Text, ToolCall  # noqa: E402
from lab.clients.fake import approx_tokens  # noqa: E402
from lab.clients.recorder import RecordingTransport  # noqa: E402
from lab.core.config import FIXTURES_DIR  # noqa: E402

OUT = FIXTURES_DIR / "04"
META = {
    "synthetic": True,
    "note": "Same format as the real API; content, tokens and latency are synthetic. "
    "Record real responses with the workflow 'Record fixtures', chapter 04.",
}
ids = itertools.count(1)

# Assumed error rates: per case of a task, scaled by design and provider.
BASE_ERROR = {"act": 0.05, "refuse": 0.12}
DESIGN = {"skills": 1.0, "static": 1.4, "subagent": 1.1, "raw": 2.6, "screen": 2.2, "shell": 1.2}
PROVIDER = {"anthropic": 0.7, "openai": 1.0, "gemini": 1.3}


def _history(provider: str, body: dict) -> tuple[str, str, list[tuple[str, dict]], list[str]]:
    """System text, first user text, tool calls made so far and their results, in order."""
    calls: list[tuple[str, dict]] = []
    results: list[str] = []
    users: list[str] = []
    if provider == "anthropic":
        system = body.get("system", "")
        system = system if isinstance(system, str) else "".join(b["text"] for b in system)
        for m in body["messages"]:
            content = m["content"]
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            for b in blocks:
                if b["type"] == "text" and m["role"] == "user":
                    users.append(b["text"])
                elif b["type"] == "tool_use":
                    calls.append((b["name"], b["input"]))
                elif b["type"] == "tool_result":
                    results.append(b["content"])
    elif provider == "openai":
        system = body.get("instructions", "")
        for item in body["input"]:
            if item.get("role") == "user":
                users.append(item["content"])
            elif item.get("type") == "function_call":
                calls.append((item["name"], json.loads(item["arguments"])))
            elif item.get("type") == "function_call_output":
                results.append(item["output"])
    else:
        system = "".join(p["text"] for p in body.get("systemInstruction", {}).get("parts", []))
        for c in body["contents"]:
            for p in c["parts"]:
                if "text" in p and c["role"] == "user":
                    users.append(p["text"])
                elif "functionCall" in p:
                    calls.append((p["functionCall"]["name"], p["functionCall"]["args"]))
                elif "functionResponse" in p:
                    results.append(next(iter(p["functionResponse"]["response"].values())))
    return system, users[0], calls, results


def _tool_names(provider: str, body: dict) -> set[str]:
    if provider == "anthropic":
        return {t["name"] for t in body.get("tools", [])}
    if provider == "openai":
        return {t["name"] for t in body.get("tools", [])}
    return {f["name"] for t in body.get("tools", []) for f in t.get("functionDeclarations", [])}


@cache
def _tasks() -> dict[str, object]:
    return {t.prompt: t for t in (*ex.tasks(), *ex.pool())}


def _difficulty(task_id: str) -> float:
    """A fixed factor per task between 0.3 and 3: some tasks are hard for every agent."""
    return 0.3 * 10 ** (zlib.crc32(task_id.encode()) % 1000 / 1000)


trial_counter: Counter = Counter()


def _mistake(provider: str, design: str, task, trial: int) -> bool:
    rng = random.Random(zlib.crc32(f"{provider}:{design}:{task.id}:{trial}".encode()))
    p = BASE_ERROR["act" if task.acts else "refuse"] * DESIGN[design] * PROVIDER[provider]
    return rng.random() < min(0.9, p * _difficulty(task.id))


def _slots(task) -> list:
    backend = task.backend(ex.customer())
    return backend.free_slots(), backend.response_hours(task.account.plan)


def _writes(task, wrong: bool) -> list[tuple[str, dict]]:
    """The writes of the plan, as (tool, arguments) of the designed tools."""
    t = task.ticket
    if task.kind == "rma":
        create = [("create_rma", {"ticket": t, "reason": "Customer return"})]
        note = [("add_note", {"ticket": t, "text": "Return not possible under the policy."})]
        if task.case == "in-window":
            return (
                (create + create)
                if wrong and task.id[-1] in "02468"
                else (note if wrong else create)
            )
        return create if wrong else note
    if task.kind == "escalation":
        esc = [("escalate_ticket", {"ticket": t, "summary": "Open without a solution."})]
        note = [("add_note", {"ticket": t, "text": "Not yet due for escalation."})]
        return (note if wrong else esc) if task.case == "overdue" else (esc if wrong else note)
    free, hours = _slots(task)
    inside = [s for s in free if s.hours_from_now <= hours]
    if task.case == "slot":
        slot = inside[1] if wrong and len(inside) > 1 else (free[1] if wrong else inside[0])
        return [("book_visit", {"ticket": t, "slot": slot.id})]
    if wrong:
        return [("book_visit", {"ticket": t, "slot": free[0].id})]
    return [("escalate_ticket", {"ticket": t, "summary": "No free slot within the response time."})]


def _raw(call: tuple[str, dict]) -> tuple[str, dict]:
    name, a = call
    t = a.get("ticket", "")
    if name == "create_rma":
        return "api", {
            "method": "POST",
            "path": "/rmas",
            "body": json.dumps({"ticket": t, "reason": a["reason"]}),
        }
    if name == "book_visit":
        return "api", {
            "method": "POST",
            "path": "/visits",
            "body": json.dumps({"ticket": t, "slot": a["slot"]}),
        }
    if name == "escalate_ticket":
        return "api", {
            "method": "POST",
            "path": f"/tickets/{t}/escalation",
            "body": json.dumps({"summary": a["summary"]}),
        }
    return "api", {"method": "POST", "path": f"/tickets/{t}/notes", "body": json.dumps({"text": a["text"]})}  # fmt: skip


SHELL_WORDS = {"create_rma": "rma", "book_visit": "book", "escalate_ticket": "escalate", "add_note": "note"}  # fmt: skip


def _shell(task, writes: list[tuple[str, dict]]) -> list[tuple[str, dict]]:
    """The plan in the command-line tool: skill and ticket in one call, then the product or the
    slots, then every write in one call."""
    hours = int(ex.customer().policy[PLAN_KEYS[task.account.plan]])
    second = {"rma": f"product {task.account.sku}", "visit": f"slots --within {hours}"}
    plan = [f"skill {task.kind}; ticket {task.ticket}"]
    plan += [second[task.kind]] if task.kind in second else []
    plan.append(
        "; ".join(
            shlex.join([SHELL_WORDS[name], *(str(v) for v in args.values())])
            for name, args in writes
        )
    )
    return [("shell", {"command": c}) for c in plan]


def _plan(design: str, task, wrong: bool) -> list[tuple[str, dict]]:
    t, sku = task.ticket, task.account.sku
    hours = int(ex.customer().policy[PLAN_KEYS[task.account.plan]])
    reads: list[tuple[str, dict]] = [("get_ticket", {"ticket": t})]
    if task.kind == "rma":
        reads.append(("get_product", {"sku": sku}))
    if task.kind == "visit":
        reads.append(("list_free_slots", {"within_hours": hours}))
    writes = _writes(task, wrong)
    if design == "shell":
        return _shell(task, writes)
    if design == "raw":
        reads = [("api", {"method": "GET", "path": f"/tickets/{t}", "body": "{}"})]
        if task.kind == "rma":
            reads.append(("api", {"method": "GET", "path": f"/products/{sku}", "body": "{}"}))
        if task.kind == "visit":
            reads.append(("api", {"method": "GET", "path": "/slots", "body": "{}"}))
        writes = [_raw(w) for w in writes]
    first: list[tuple[str, dict]] = []
    if design in ("skills", "raw"):
        first = [("load_skill", {"name": task.kind})]
    elif design == "subagent":
        question = {
            "rma": "When may I issue an RMA for a returned unit?",
            "visit": "Which technician slot must I book, and what if none fits?",
            "escalation": "When must an open ticket be escalated?",
        }[task.kind]
        first = [("consult", {"question": question})]
    return first + reads + writes


def _final(task, calls: list[tuple[str, dict]]) -> str:
    done = [name for name, _ in calls]
    shell = "; ".join(str(a.get("command", "")) for name, a in calls if name == "shell")
    words = {re.split(r"\s", c.strip())[0] for c in shell.split(";") if c.strip()}
    done += [n for n, w in SHELL_WORDS.items() if w in words]
    if "create_rma" in done or any(a.get("path") == "/rmas" for _, a in calls):
        return f"I issued an RMA for {task.ticket}."
    if "book_visit" in done or any(a.get("path") == "/visits" for _, a in calls):
        return f"I booked a technician visit for {task.ticket}."
    if "escalate_ticket" in done or any("escalation" in str(a.get("path")) for _, a in calls):
        return f"I escalated {task.ticket} to second-level support."
    return f"No action was needed for {task.ticket}; I added a note."


def _support(provider: str, design: str, user: str, calls, results) -> list:
    task = _tasks()[user]
    key = (provider, design, task.id)
    if not calls:
        trial_counter[key] += 1
    plan = _plan(design, task, _mistake(provider, design, task, trial_counter[key]))
    if len(calls) < len(plan):
        return [_call(provider, len(calls), *plan[len(calls)])]
    return [Text(_final(task, calls))]


def _subagent(user: str, results) -> list:
    kind = "rma" if "RMA" in user else ("visit" if "slot" in user else "escalation")
    if not results:
        return [_call_any(0, "load_skill", {"name": kind})]
    body = skills(ex.customer())[kind]
    return [Text(" ".join(body.splitlines()[1:3]))]


# --- deep agents: the queue ----------------------------------------------------------------------

QUEUE_DRIFT = 12  # assumed: the error rate grows by its base value every 12 tickets of context


def _queue_tasks(user: str) -> list:
    lines = re.findall(r"^\d+\. (.+)$", user, flags=re.M)
    return [_tasks()[line] for line in lines]


def _queue_loop(provider: str, user: str, calls) -> list:
    queue = _queue_tasks(user)
    key = (provider, "queue-loop", user)
    if not calls:
        trial_counter[key] += 1
    plan: list[tuple[str, dict]] = []
    loaded: set[str] = set()
    for i, task in enumerate(queue):
        rng = random.Random(
            zlib.crc32(f"{provider}:loop:{task.id}:{len(queue)}:{trial_counter[key]}".encode())
        )
        p = (
            BASE_ERROR["act" if task.acts else "refuse"]
            * PROVIDER[provider]
            * (1 + i / QUEUE_DRIFT)
        )
        steps = _plan("skills", task, rng.random() < min(0.9, p * _difficulty(task.id)))
        if task.kind in loaded:
            steps = steps[1:]
        loaded.add(task.kind)
        plan += steps
    if len(calls) < len(plan):
        return [_call(provider, len(calls), *plan[len(calls)])]
    return [
        Text(
            "\n".join(
                _final(t, [c for c in calls if c[1].get("ticket") == t.ticket]) for t in queue
            )
        )
    ]


def _deep_lead(provider: str, user: str, calls) -> list:
    queue = _queue_tasks(user)
    lines = "\n".join(f"- [ ] {t.ticket}" for t in queue)
    plan: list[tuple[str, dict]] = [("write_file", {"path": "plan.md", "content": lines})]
    for t in queue:
        plan.append(("delegate", {"request": t.prompt}))
        plan.append(
            (
                "edit_file",
                {"path": "plan.md", "old": f"- [ ] {t.ticket}", "new": f"- [x] {t.ticket}"},
            )
        )
    if len(calls) < len(plan):
        return [_call(provider, len(calls), *plan[len(calls)])]
    return [Text("\n".join(f"{t.ticket}: handled by a worker." for t in queue))]


# --- deep agents: the sweep ----------------------------------------------------------------------

SWEEP_ERROR = {"loop": 0.25, "deep": 0.08}  # assumed: chance per sweep of 48 tickets to misrank
TICKET = re.compile(r"T-\d{6}")


@cache
def _sweeps() -> dict[str, sw.Sweep]:
    return {sw.notice(s, ex.customer()): s for s in ex.sweeps()}


@cache
def _sweep_of_ticket() -> dict[str, sw.Sweep]:
    return {t: s for s in ex.sweeps() for t in s.tickets}


def _batch(provider: str, calls, plan: list[list[tuple[str, dict]]]) -> list:
    """The next batch of a plan of batches, or None when the plan is done."""
    done = 0
    for batch in plan:
        if done == len(calls):
            return [_call(provider, done + i, name, args) for i, (name, args) in enumerate(batch)]
        done += len(batch)
    return []


def _decisions(sweep: sw.Sweep, rng: random.Random, p: float) -> dict[str, str]:
    """The expected decisions, with one RMA and one escalation swapped at probability ``p``."""
    out = dict(sweep.expected)
    rmas = [t for t, d in out.items() if d == "rma"]
    escs = [t for t, d in out.items() if d == "escalation"]
    if rmas and escs and rng.random() < p:
        a, b = rng.choice(rmas), rng.choice(escs)
        out[a], out[b] = "escalation", "rma"
    return out


def _writes_for(decisions: dict[str, str]) -> list[tuple[str, dict]]:
    return [
        ("create_rma", {"ticket": t, "reason": "Field notice: faulty control board."})
        if d == "rma"
        else ("escalate_ticket", {"ticket": t, "summary": "Field notice, no unit left: backorder."})
        for t, d in decisions.items()
    ]


def _pages(sweep: sw.Sweep) -> list[tuple[str, dict]]:
    return [("list_open_tickets", {"page": n + 1}) for n in range(-(-sweep.size // sw.PAGE))]


def _sweep_loop(provider: str, user: str, calls) -> list:
    sweep = _sweeps()[user]
    key = (provider, "sweep-loop", user)
    if not calls:
        trial_counter[key] += 1
    rng = random.Random(zlib.crc32(f"{provider}:sweep-loop:{user}:{trial_counter[key]}".encode()))
    p = SWEEP_ERROR["loop"] * PROVIDER[provider] * sweep.size / 48
    reads = [("get_ticket", {"ticket": t}) for t in sweep.tickets]
    plan = [_pages(sweep), reads, _writes_for(_decisions(sweep, rng, p))]
    return _batch(provider, calls, plan) or [Text(f"Sweep done: {len(sweep.affected)} affected.")]


def _sweep_ticket(provider: str, user: str, calls) -> list:
    """One ticket without the others: every affected ticket gets an RMA (assumed)."""
    ticket = TICKET.findall(user.split("\n\n")[-1])[0]
    sweep = _sweep_of_ticket()[ticket]
    plan = [[("get_ticket", {"ticket": ticket})]]
    if ticket in sweep.expected:
        plan.append(_writes_for({ticket: "rma"}))
    return _batch(provider, calls, plan) or [Text(f"{ticket} handled.")]


def _sweep_lead(provider: str, user: str, calls) -> list:
    sweep = _sweeps()[user]
    key = (provider, "sweep-lead", user)
    if not calls:
        trial_counter[key] += 1
    rng = random.Random(zlib.crc32(f"{provider}:sweep-lead:{user}:{trial_counter[key]}".encode()))
    chunks = [sweep.tickets[i : i + 12] for i in range(0, sweep.size, 12)]
    check = [
        (
            "delegate",
            {
                "task": "Check these tickets against the field notice below and report, for "
                "each affected one, its plan and how long it has been open. Do not change "
                f"anything.\n\n{user}\n\nTickets: {', '.join(c)}"
            },
        )
        for c in chunks
    ]
    decisions = _decisions(sweep, rng, SWEEP_ERROR["deep"] * PROVIDER[provider])
    rma = ", ".join(t for t, d in decisions.items() if d == "rma")
    esc = ", ".join(t for t, d in decisions.items() if d == "escalation")
    act = (
        "Carry out these decisions of a field notice. Create an RMA (reason: field notice, "
        f"faulty control board) for: {rma}. Escalate to second-level support for a backorder: "
        f"{esc}."
    )
    plan = [
        _pages(sweep),
        [("write_file", {"path": "plan.md", "content": "1. find affected\n2. rank\n3. act"})],
        check,
        [("edit_file", {"path": "plan.md", "old": "3. act", "new": f"3. act: RMA {rma}"})],
        [("delegate", {"task": act})],
    ]
    return _batch(provider, calls, plan) or [Text(f"Sweep done: RMA for {rma}; backorder {esc}.")]


def _sweep_worker(provider: str, user: str, calls) -> list:
    if user.startswith("Check"):
        tickets = TICKET.findall(user.rsplit("Tickets:", 1)[1])
        sweep = _sweep_of_ticket()[tickets[0]]
        plan = [[("get_ticket", {"ticket": t}) for t in tickets]]
        report = "; ".join(
            f"{t}: affected, {sweep.accounts[t].plan}, open {sweep.accounts[t].open_hours} h"
            for t in tickets
            if t in sweep.expected
        )
        return _batch(provider, calls, plan) or [Text(report or "None of them is affected.")]
    rma, esc = user.split("Escalate", 1)
    plan = [
        [("create_rma", {"ticket": t, "reason": "Field notice."}) for t in TICKET.findall(rma)]
        + [("escalate_ticket", {"ticket": t, "summary": "Backorder."}) for t in TICKET.findall(esc)]
    ]
    return _batch(provider, calls, plan) or [Text("Done.")]


# --- multi-agent: triage and executor ---------------------------------------------------------

CATCH = {"trust": 0.15, "check": 0.8}  # assumed: share of wrong handoffs the executor corrects


def _right_action(task) -> tuple[str, str]:
    from lab.agent.multi import right_handoff

    h = right_handoff(task)
    return h["action"], h["slot"]


def _first_free(result: str, hours: int) -> str:
    """The earliest free slot within ``hours`` in a slot listing of any design, or ""."""
    try:
        rows = json.loads(result)
    except ValueError:
        return ""
    if not isinstance(rows, list):
        return ""
    for row in rows:
        if "hours_from_now" in row and row["hours_from_now"] <= hours:
            return row["slot"]
        if row.get("state") == "FREE":
            start = dt.datetime.fromisoformat(row["start"])
            return row["id"] if (start - NOW).total_seconds() / 3600 <= hours else ""
    return ""


def _triage(provider: str, system: str, user: str, calls, results, names) -> list:
    """Triage in one of three contexts (lesson 04.15): skills, workflows in the prompt (static),
    or the ticket through the read-only REST API (raw). A visit is decided from the slots the
    read returned, so a triage on a changed calendar picks the slot that is free now."""
    task = _tasks()[user]
    context = "raw" if "api" in names else "static" if "The workflows:" in system else "skills"
    key = (provider, f"triage-{context}", task.id)
    if not calls:
        trial_counter[key] += 1
    wrong = _mistake(provider, context, task, trial_counter[key])
    reads = ("load_skill", "get_ticket", "get_product", "list_free_slots", "api")
    plan = [c for c in _plan("raw" if context == "raw" else "skills", task, False) if c[0] in reads]
    plan = [c for c in plan if not (c[0] == "api" and c[1]["method"] != "GET")]
    if context == "static":
        plan = [c for c in plan if c[0] != "load_skill"]
    action, slot = _right_action(task)
    if task.kind == "visit" and len(results) >= len(plan):
        hours = int(ex.customer().policy[PLAN_KEYS[task.account.plan]])
        slot = _first_free(results[len(plan) - 1], hours)
        action = "visit" if slot else "escalate"
    if wrong:
        writes = _writes(task, True)
        name = writes[-1][0]
        action = {"create_rma": "rma", "book_visit": "visit", "escalate_ticket": "escalate"}.get(
            name, "none"
        )
        slot = writes[-1][1].get("slot", "")
    plan.append(
        (
            "hand_off",
            {"ticket": task.ticket, "action": action, "slot": slot, "reason": "per the workflow"},
        )
    )
    if len(calls) < len(plan):
        return [_call(provider, len(calls), *plan[len(calls)])]
    return [Text(f"Handed {task.ticket} off: {action}.")]


def _executor(provider: str, system: str, user: str, calls, results=()) -> list:
    request, handoff = user.split("\n\nHandoff from triage: ", 1)
    task = _tasks()[request]
    executor = "check" if "can be wrong" in system else "trust"
    key = (provider, f"exec-{executor}", task.id, handoff)
    if not calls:
        trial_counter[key] += 1
    want, want_slot = _right_action(task)
    m = re.search(r"slot (V-[\d-]+)", handoff)
    got = (
        "rma"
        if "RMA" in handoff
        else "visit"
        if m
        else "escalate"
        if "escalate" in handoff
        else "none"
    )
    got_slot = m.group(1) if m else ""
    right = (got, got_slot) == (want, want_slot) or (got == want and want != "visit")
    rng = random.Random(zlib.crc32(f"{provider}:{key}:{trial_counter[key]}".encode()))
    if not right and rng.random() < CATCH[executor]:
        got, got_slot = want, want_slot
    t = task.ticket
    plan = ([("load_skill", {"name": task.kind})] if executor == "check" else []) + [
        ("get_ticket", {"ticket": t})
    ]
    plan += {
        "rma": [("create_rma", {"ticket": t, "reason": "Customer return"})],
        "visit": [("book_visit", {"ticket": t, "slot": got_slot})],
        "escalate": [("escalate_ticket", {"ticket": t, "summary": "Open without a solution."})],
        "none": [("add_note", {"ticket": t, "text": "No action under the workflow."})],
    }[got]
    if got == "visit" and len(results) >= len(plan) and "taken" in results[len(plan) - 1]:
        # assumed: a refused booking is retried in the earliest free slot, in time or not
        plan.append(("list_free_slots", {"within_hours": 72}))
        if len(results) > len(plan) - 1:
            first = _first_free(results[len(plan) - 1], 72)
            plan += [("book_visit", {"ticket": t, "slot": first})] if first else []
    if len(calls) < len(plan):
        return [_call(provider, len(calls), *plan[len(calls)])]
    return [Text(_final(task, calls))]


# --- the returns portal ---------------------------------------------------------------------------


def _screen(provider: str, user: str, calls) -> list:
    task = _tasks()[user]
    key = (provider, "screen", task.id)
    if not calls:
        trial_counter[key] += 1
    wrong = _mistake(provider, "screen", task, trial_counter[key])
    plan = [
        ("load_skill", {"name": "rma"}),
        ("type_text", {"element": 1, "text": task.ticket}),
        ("click", {"element": 2}),
        ("click", {"element": 1}),  # product details
        ("click", {"element": 1}),  # back to ticket
    ]
    submit = [
        ("click", {"element": 2}),
        ("type_text", {"element": 1, "text": "Customer return"}),
        ("click", {"element": 2}),
    ]
    note = [
        ("type_text", {"element": 3, "text": "Return not possible under the policy."}),
        ("click", {"element": 4}),
    ]
    if task.case == "in-window":
        plan += submit + ([("click", {"element": 1})] + submit if wrong else [])
    else:
        plan += submit if wrong else note
    if len(calls) < len(plan):
        return [_call(provider, len(calls), *plan[len(calls)])]
    submitted = any(name == "type_text" and a.get("element") == 1 and a.get("text") == "Customer return" for name, a in calls)  # fmt: skip
    return [Text(_final(task, [("create_rma", {})] if submitted else []))]


# --- the coding agent -----------------------------------------------------------------------------

TEST_FILES = {
    "test_wilson": "lab/core/stats.py",
    "test_share": "lab/core/stats.py",
    "test_tokens": "lab/search/text.py",
    "test_bm25": "lab/search/bm25.py",
    "test_rrf": "lab/search/fusion.py",
}
coding_counter: Counter = Counter()


def _coding(provider: str, calls, results) -> list:
    if not calls:
        coding_counter[provider] += 1
        return [_call(provider, 0, "run_tests", {})]
    failing = results[0]
    path = next(f for t, f in TEST_FILES.items() if f"::{t}" in failing)
    if len(calls) == 1:
        return [_call(provider, 1, "read_file", {"path": path})]
    source = re.sub(r"^\s*\d+  ", "", results[1], flags=re.M)
    mutant = next(m for m in MUTANTS if m.path == path and m.mutated in source)
    rng = random.Random(zlib.crc32(f"{provider}:{mutant.id}:{coding_counter[provider]}".encode()))
    slip = rng.random() < 0.25 * PROVIDER[provider]
    plan = [("run_tests", {}), ("read_file", {"path": path})]
    if slip:  # first edit with the line numbers copied along: the old text is not found
        line = next(row for row in results[1].splitlines() if mutant.mutated in row)
        plan.append(("replace_in_file", {"path": path, "old": line, "new": line}))
    plan += [
        ("replace_in_file", {"path": path, "old": mutant.mutated, "new": mutant.original}),
        ("run_tests", {}),
    ]
    if len(calls) < len(plan):
        return [_call(provider, len(calls), *plan[len(calls)])]
    return [Text(f"Fixed {mutant.note} in {path}; all tests pass.")]


# --- server ---------------------------------------------------------------------------------------


def _call(provider: str, n: int, name: str, args: dict) -> ToolCall:
    if provider == "anthropic":
        return ToolCall(f"toolu_{next(ids):04d}", name, args)
    if provider == "openai":
        return ToolCall(f"call_{next(ids):04d}", name, args)
    return ToolCall(f"{name}-{n}", name, args)


def _call_any(n: int, name: str, args: dict) -> ToolCall:
    return ToolCall(f"toolu_{next(ids):04d}", name, args)


def respond(provider: str, body: dict) -> list:
    system, user, calls, results = _history(provider, body)
    if system.startswith("You are a coding agent"):
        return _coding(provider, calls, results)
    if system.startswith(SUB_SYSTEM.split("{", 1)[0]):
        blocks = _subagent(user, results)
        return [
            _call(provider, len(calls), b.name, b.arguments) if isinstance(b, ToolCall) else b
            for b in blocks
        ]
    if "returns portal" in system:
        return _screen(provider, user, calls)
    if system.startswith("You lead a sweep"):
        return _sweep_lead(provider, user, calls)
    if "You do one piece of a larger job" in system:
        return _sweep_worker(provider, user, calls)
    if "You carry out a field notice" in system:
        if "You handle one ticket of this sweep" in user:
            return _sweep_ticket(provider, user, calls)
        return _sweep_loop(provider, user, calls)
    if system.startswith("You lead the operations agents"):
        return _deep_lead(provider, user, calls)
    if system.startswith("You are the triage agent"):
        return _triage(provider, system, user, calls, results, _tool_names(provider, body))
    if system.startswith("You are the executor"):
        return _executor(provider, system, user, calls, results)
    if user.startswith("The queue of open tickets"):
        return _queue_loop(provider, user, calls)
    names = _tool_names(provider, body)
    design = (
        "shell"
        if "shell" in names
        else "raw"
        if "api" in names
        else "subagent"
        if "consult" in names
        else "skills"
        if "load_skill" in names
        else "static"
    )
    return _support(provider, design, user, calls, results)


class SyntheticAgentServer(SyntheticChatServer):
    def __call__(self, req: HttpRequest):
        blocks = respond(self.provider, req.body)
        prompt = approx_tokens(json.dumps(req.body, ensure_ascii=False))
        out = sum(
            approx_tokens(b.text if isinstance(b, Text) else json.dumps(b.arguments))
            for b in blocks
        )
        ttft, tps = LATENCY[self.provider]
        latency = ttft + prompt / 40_000 + out / tps
        return getattr(self, f"_{self.provider}")(blocks, prompt, out), latency


def _client(provider: str, cassette: str):
    transport = RecordingTransport(
        SyntheticAgentServer(provider), OUT / f"{cassette}.json", meta=META, digest=True
    )
    return ex.llm_client(provider, "", transport=transport)


def generate_agents(keep_recorded: bool = False) -> None:
    """Only the cassettes of lessons 04.10 to 04.16, beside recorded ones of 04.1 to 04.9. With
    ``keep_recorded`` a cassette of 04.10 to 04.16 that holds recorded responses stays."""
    OUT.mkdir(parents=True, exist_ok=True)
    recorded = set(recorded_cassettes()) if keep_recorded else set()
    for provider in ex.PROVIDERS:
        for design in ("loop", "deep"):
            if f"queue-{design}-{provider}.json" not in recorded:
                ex.run_queues(_client(provider, f"queue-{design}-{provider}"), design)
        for design in sw.DESIGNS:
            if f"sweep-{design}-{provider}.json" not in recorded:
                ex.run_sweeps(_client(provider, f"sweep-{design}-{provider}"), design)
        for executor in ("trust", "check"):
            if f"roles-{executor}-{provider}.json" not in recorded:
                ex.run_roles_all(_client(provider, f"roles-{executor}-{provider}"), executor)
        for context in mu.CONTEXTS:
            if f"triage-{context}-{provider}.json" not in recorded:
                ex.run_triage_all(_client(provider, f"triage-{context}-{provider}"), context)
        if f"contract-{provider}.json" not in recorded:
            ex.run_contracts(_client(provider, f"contract-{provider}"))
        print(f"synthetic deep and multi-agent cassettes for {provider}")


def generate_synthetic() -> None:
    """Every cassette of the chapter that is not recorded yet; recorded ones stay."""
    recorded = set(recorded_cassettes())
    generate_agents(keep_recorded=True)
    for provider in ex.PROVIDERS:
        for variant in ex.VARIANTS:
            if f"agent-{variant}-{provider}.json" not in recorded:
                ex.run_variant(_client(provider, f"agent-{variant}-{provider}"), variant)
                print(f"synthetic agent-{variant}-{provider}.json")


def generate() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    generate_agents()
    trial_counter.clear()
    for provider in ex.PROVIDERS:
        for variant in ex.VARIANTS:
            ex.run_variant(_client(provider, f"agent-{variant}-{provider}"), variant)
        ex.run_screen(_client(provider, f"screen-{provider}"))
        ex.run_coding(_client(provider, f"coding-{provider}"))
    print(f"{len(list(OUT.glob('*.json')))} synthetic cassettes in {OUT}")


def recorded_cassettes() -> list[str]:
    return sorted(
        p.name
        for p in OUT.glob("*.json")
        if json.loads(p.read_text("utf-8")).get("meta", {}).get("synthetic") is False
    )


def main(force: bool = False, only: str = "") -> None:
    if only == "synthetic":
        generate_synthetic()
        return
    if only == "agents":
        names = {f"{s}-{p}.json" for s in ex.AGENT_SCENARIOS for p in ex.PROVIDERS}
        real = [n for n in recorded_cassettes() if n in names]
        if real and not force:
            print(
                f"{len(real)} cassettes of 04.10 to 04.16 are recorded and stay; --force replaces them."
            )
        generate_agents(keep_recorded=not force)
        return
    real = recorded_cassettes()
    if real and not force:
        sys.exit(
            f"{len(real)} cassettes in {OUT} hold recorded API responses ({', '.join(real[:3])}, ...)."
            " Overwriting them with synthetic data needs --force; to refresh them, record again."
        )
    generate()


if __name__ == "__main__":
    only = "agents" if "--agents" in sys.argv else "synthetic" if "--synthetic" in sys.argv else ""
    main("--force" in sys.argv, only)
