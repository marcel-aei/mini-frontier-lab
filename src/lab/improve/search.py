"""Two ways to look for better instructions, with the same writer and the same number of episodes.

``reflect`` shows the writer the tickets that failed, with what the model saw, did and should have
done, and the scores of its earlier attempts. ``blind`` asks the same writer for another wording and
shows neither. Every attempt is measured on the same batches as the best one so far and replaces it
only if it gets more tickets right. What the search reports about itself is the result it selected on;
``scripts/improve_search.py`` measures the winners again on batches that no search has seen.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Sequence
from dataclasses import replace

from lab.clients.base import LLMClient, Message
from lab.evals.env import ASKS, EnvTask, skills
from lab.improve import tasks as T
from lab.improve.episodes import Variant
from lab.posttrain.teachers import customer

WORKFLOWS = ("rma", "visit", "escalation")
MAX_CHARS = 1200  # of an addition: a longer text costs tokens in every conversation
SHOWN = 12  # failed tickets per reflection

ABOUT = """A small language model handles service tickets of a heating company with tools. It gets one \
ticket per conversation, loads the workflow text that fits, looks up the ticket and the product, and then acts \
(create_rma, book_visit, escalate_ticket, send_email) or writes a note. You can change neither the model \
nor the tools. You may add text to the system prompt and to the three workflow texts. The model is small: \
short, concrete instructions work better than long ones.

The workflow texts, as one customer has them (each customer has other numbers):

{workflows}

Additions in use now:
{current}
"""
ANSWER = """
Answer with one JSON object and nothing else: {"idea": "one sentence", "prompt": "...", "rma": "...", \
"visit": "...", "escalation": "..."}. Each text is the complete addition (it replaces the one in use now), at \
most %d characters, empty if you want none. Write no numbers of a single customer and no ticket numbers."""
BLIND = (
    "\nWrite another set of additions that might make the model more reliable. This is attempt {n}."
)
REFLECT = """
Attempts so far (tickets handled right, out of {total}):
{history}

Tickets that failed with the additions in use now:
{failures}

Find out what these failures have in common, and write additions that prevent them without harming the \
tickets that work."""
SKILLS = """
Tickets that failed:
{failures}

Write up to {n} separate skills. Each one is a short rule against one kind of failure, and has to make \
sense without the others. Answer with one JSON list and nothing else: [{{"name": "two-or-three-words", \
"workflow": "prompt, rma, visit or escalation", "text": "at most 500 characters"}}]. Write no numbers \
of a single customer and no ticket numbers."""


class ProposalError(ValueError):
    """The writer's answer cannot be used."""


def score(body: dict) -> tuple[int, int]:
    """Tickets handled right, and tickets."""
    modes = [m for e in body["episodes"] for m in e["modes"].values()]
    return sum(m == "ok" for m in modes), len(modes)


def _should(task: EnvTask, ticket) -> str:
    names = {"rma": "create_rma and an email with the number", "visit": "book_visit", "escalation": "escalate_ticket"}  # fmt: skip
    if ticket.case == "same-unit-twin":
        return "no return: the other ticket about this unit already got one; a note"
    if not ticket.expected:
        return "none of these actions; a note with the reason"
    return ", ".join(names[k] + (f" in slot {v}" if v else "") for k, _, v in ticket.expected)


def failures(body: dict, requests: dict[str, EnvTask], n: int = SHOWN, seed: int = 0) -> str:
    """Up to ``n`` failed tickets, as different in kind as possible: what the model saw and did,
    and what the verifier expected."""
    found: dict[tuple, list[str]] = {}
    for e in body["episodes"]:
        task = requests[e["task"]]
        for t in task.tickets:
            if e["modes"][t.ticket] == "ok" or not e["calls"]:
                continue
            if t.case == "same-unit":  # judged with its second ticket, and that one is shown
                continue
            mine = [c for c in e["calls"] if c[1].get("ticket") == t.ticket
                    or (c[0] == "get_product" and c[1].get("sku") == t.account.sku)
                    or (c[0] == "send_email" and c[1].get("to") == t.email)]  # fmt: skip
            if t.kind == "visit":
                mine += [c for c in e["calls"] if c[0] == "list_free_slots"][:1]
            lines = [f"  {name}({json.dumps(args)}) -> {str(result)[:700]}" for name, args, result, _ in mine]  # fmt: skip
            text = f"- Request: {ASKS[t.kind]}\n" + "\n".join(lines)
            text += f"\n  Should have done: {_should(task, t)}"
            found.setdefault((t.kind, t.case, e["modes"][t.ticket]), []).append(text)
    rng = random.Random(seed)
    groups = sorted(found.values(), key=len, reverse=True)
    for g in groups:
        rng.shuffle(g)
    picked: list[str] = []
    while groups and len(picked) < n:  # one of each kind, the frequent kinds first, then again
        for g in groups:
            if len(picked) < n:
                picked.append(g.pop())
        groups = [g for g in groups if g]
    return "\n".join(picked) or "(none)"


def additions(v: Variant) -> dict[str, str]:
    return {"prompt": v.prompt, **{w: "" for w in WORKFLOWS}, **dict(v.rules)}


def about(v: Variant) -> str:
    texts = skills(customer(T.DEV_SEEDS[0]))
    flow = "\n\n".join(f"[{w}]\n{texts[w]}" for w in WORKFLOWS)
    return ABOUT.format(workflows=flow, current=json.dumps(additions(v), indent=1))


def _json(text: str, opening: str, closing: str):
    a, b = text.find(opening), text.rfind(closing)
    if a < 0 or b < a:
        raise ProposalError("no JSON in the answer")
    try:
        return json.loads(text[a : b + 1])
    except json.JSONDecodeError as e:
        raise ProposalError(f"unreadable JSON: {e}") from e


def _clean(text, limit: int) -> str:
    text = str(text or "").strip()
    if len(text) > limit:
        raise ProposalError(f"{len(text)} characters, at most {limit}")
    if re.search(r"\bT-\d{4,}|\bSN-|@mail\.example", text):
        raise ProposalError("names a ticket, a unit or a person")
    return text


def read_variant(text: str, name: str, base: Variant) -> tuple[Variant, str]:
    """The writer's answer as a variant; only its texts are taken from it."""
    d = _json(text, "{", "}")
    texts = {k: _clean(d.get(k), MAX_CHARS) for k in ("prompt", *WORKFLOWS)}
    rules = tuple((w, texts[w]) for w in WORKFLOWS if texts[w])
    return replace(base, name=name, prompt=texts["prompt"], rules=rules), str(d.get("idea", ""))


def read_skills(text: str, base: Variant, n: int) -> list[Variant]:
    """One variant per skill: the system in use with this skill alone."""
    out = []
    for d in _json(text, "[", "]")[:n]:
        where, rule = d.get("workflow"), _clean(d.get("text"), 500)
        name = re.sub(r"[^a-z0-9]+", "-", str(d.get("name", "")).lower()).strip("-")[:40]
        if where not in ("prompt", *WORKFLOWS) or not rule or not name:
            raise ProposalError(f"incomplete skill {d}")
        add = {"prompt": rule} if where == "prompt" else {"rules": ((where, rule),)}
        out.append(replace(base, name=f"skill-{name}", **add))
    return out


def together(base: Variant, parts: Sequence[Variant], name: str) -> Variant:
    """All skills at once."""
    prompt = "\n".join(p.prompt for p in parts if p.prompt)
    rules = {w: "\n".join(t for p in parts for k, t in p.rules if k == w) for w in WORKFLOWS}
    return replace(base, name=name, prompt=prompt, rules=tuple((w, t) for w, t in rules.items() if t))  # fmt: skip


class Writer:
    """The model that writes instructions, with its bill. It stops at ``max_usd``."""

    def __init__(self, client: LLMClient, max_usd: float):
        self.client, self.max_usd, self.usd = client, max_usd, 0.0

    def ask(self, text: str, max_tokens: int = 16_000) -> dict:
        if self.usd >= self.max_usd:
            raise RuntimeError(f"the writer has spent its {self.max_usd} USD")
        r = self.client.complete([Message.user(text)], max_tokens=max_tokens)
        self.usd += r.cost_usd
        return {"question": text, "answer": r.text, "usd": r.cost_usd, "stop": r.stop_reason,
                "input_tokens": r.usage.input_tokens, "output_tokens": r.usage.output_tokens}  # fmt: skip


def search(
    way: str,
    repeat: int,
    writer: Writer,
    evaluate: Callable[[str, Variant], dict],
    first: dict,
    requests: dict[str, EnvTask],
    base: Variant,
    attempts: int,
    save: Callable[[dict], None] = lambda _: None,
) -> dict:
    """One search. ``first`` is the measurement of ``base`` on the same batches. An answer that
    cannot be used counts as an attempt without episodes."""
    best, body = base, first
    right, total = score(first)
    start, log = right, []
    for n in range(1, attempts + 1):
        name = f"{way}-{repeat}-{n}"
        if way == "blind":
            ask = about(best) + BLIND.format(n=n)
        else:
            tried = [f"- {x['idea']}: {x['right']}" for x in log if "right" in x]
            history = "\n".join([f"- no additions: {start}", *tried])
            ask = about(best) + REFLECT.format(total=total, history=history,
                                               failures=failures(body, requests, seed=100 * repeat + n))  # fmt: skip
        entry = {"attempt": n, "name": name}
        log.append(entry)
        entry |= writer.ask(ask + ANSWER % MAX_CHARS)
        try:
            candidate, entry["idea"] = read_variant(entry["answer"], name, base)
        except ProposalError as e:
            entry["refused"] = str(e)
            continue
        entry["variant"] = candidate.to_dict()
        new = evaluate(name, candidate)
        entry["right"] = score(new)[0]
        entry["taken"] = entry["right"] > right
        if entry["taken"]:
            best, body, right = candidate, new, entry["right"]
        save({"way": way, "repeat": repeat, "log": log})
    return {"way": way, "repeat": repeat, "start": start, "tickets": total, "right": right,
            "best": best.to_dict(), "log": log}  # fmt: skip
