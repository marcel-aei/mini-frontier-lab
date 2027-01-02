"""Stand-ins for the model: they rehearse a run on a CPU, and the tests know what they must get."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from lab.clients.base import Response, Text, ToolCall, ToolResult, Usage
from lab.evals.env import EnvTask

TOOLS = {"rma": "create_rma", "visit": "book_visit", "escalation": "escalate_ticket"}


@dataclass
class Oracle:
    """Works every ticket the request names as the workflow demands. ``forgets`` makes it act on a
    second ticket about the same unit unless the request itself says that an RMA exists: what any
    agent does that cannot know of the first one."""

    task: EnvTask
    forgets: bool = True
    provider: str = "standin"
    requests: list[str] = field(default_factory=list)
    calls: int = 0

    def complete(self, messages, *, system=None, tools=(), max_tokens=1024) -> Response:
        ask = messages[0].content[0].text
        if len(messages) == 1:
            self.requests.append(ask)
        named, _, before = ask.partition("Already done")
        plan: list[tuple[str, dict]] = []
        seen: set[str] = set()
        for t in self.task.tickets:
            if t.ticket not in named:
                continue
            plan.append(("get_ticket", {"ticket": t.ticket}))
            expected = t.expected
            if t.case == "same-unit-twin" and self.forgets:
                known = t.account.serial in seen or t.account.serial in before
                expected = () if known else (("rma", t.ticket, ""),)
            seen.add(t.account.serial)
            for kind, ticket, value in expected:
                args = {"rma": {"reason": "due"}, "visit": {"slot": value}, "escalation": {"summary": "due"}}  # fmt: skip
                plan.append((TOOLS[kind], {"ticket": ticket, **args[kind]}))
                if kind == "rma":
                    plan.append(("send_email", {"to": t.email, "subject": "Return"}))
        step = sum(m.role == "assistant" for m in messages)
        if step == len(plan):
            return Response("standin", "standin", (Text("Done."),), "end_turn", Usage(1, 1))
        name, args = plan[step]
        if name == "send_email":  # the number is in the result before
            last = next(b for b in messages[-1].content if isinstance(b, ToolResult))
            args = {**args, "body": last.content}
        self.calls += 1
        call = ToolCall(f"call-{self.calls}", name, args)
        return Response("standin", "standin", (call,), "tool_use", Usage(1, 1))


@dataclass
class Careless(Oracle):
    """Gets a return right that came too late only if an instruction says ``compare``: a failure
    that a writer can find by reading, for the rehearsal of a search."""

    variant: object = None
    seed: int = 0

    def __post_init__(self) -> None:
        from dataclasses import replace

        text = " ".join([self.variant.prompt, *(t for _, t in self.variant.rules)]).lower()
        if "compare" in text:
            return

        def late(t):
            return replace(t, expected=(("rma", t.ticket, ""),)) if t.case == "too-late" else t

        self.task = replace(self.task, tickets=tuple(map(late, self.task.tickets)))


@dataclass
class ScriptedWriter:
    """Writes useful instructions only after it has been shown the failures."""

    provider: str = "standin"

    def complete(self, messages, *, system=None, tools=(), max_tokens=1024) -> Response:
        ask = messages[0].content[0].text
        if "JSON list" in ask:
            text = ('[{"name": "late returns", "workflow": "rma", "text": "Compare the days with the window."},'
                    ' {"name": "be polite", "workflow": "prompt", "text": "Be polite."}]')  # fmt: skip
        elif "Tickets that failed" in ask:
            text = (
                'Here: {"idea": "late", "prompt": "", "rma": "Compare the days with the window."}'
            )
        else:
            text = '{"idea": "tone", "prompt": "Be careful.", "rma": ""}'
        return Response("standin", "claude-opus-5-5", (Text(text),), "end_turn", Usage(100, 50))


class Pretend:
    """Engine and learner at once, without a model: every step raises the share of late returns
    handled right, and the engine plays with the share of the weights it was last given."""

    lora = ("one",)

    def __init__(self) -> None:
        self.skill, self.served = 0.2, 0.2

    def step(self, groups) -> dict:
        assert all(0 < sum(g["rewards"]) < len(g["rewards"]) for g in groups)
        assert all(len(g["turns"]) == len(g["rewards"]) for g in groups)
        self.skill = min(1.0, self.skill + 0.2)
        return {"turns": sum(len(t) for g in groups for t in g["turns"]), "gap": 0.0}

    def export(self, dst, scale: float = 1.0) -> None:
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "weights").write_text(str(scale * self.skill))

    def load(self, path) -> None:
        self.served = float((path / "weights").read_text())

    def probe(self) -> list:
        return [self.served] * 4

    def client(self, seed: int, task: EnvTask, turns: list):
        from lab.improve.episodes import Variant

        knows = random.Random(seed).random() < self.served
        turns.append({"prompt": [1], "reply": [2], "lp": [-0.1]})
        return Careless(task, variant=Variant("x", prompt="compare" if knows else ""))


def learner_thread(folder, pretend: Pretend):
    """``Pretend`` behind the same files as the real learner."""
    import threading

    from lab.improve.learn import LearnerProcess, learner_loop

    threading.Thread(target=learner_loop, args=(folder, lambda: pretend, 0.01), daemon=True).start()
    return LearnerProcess(folder)
