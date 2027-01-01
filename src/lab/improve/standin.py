"""Stand-ins for the model: they rehearse a run on a CPU, and the tests know what they must get."""

from __future__ import annotations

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
