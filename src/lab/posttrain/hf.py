"""An open-weight model as an agent of chapter 05: a client that runs a Hugging Face model in the
same process and speaks the lab's ``LLMClient`` protocol.

Every agent of the course talks to a model through ``complete(messages, system, tools)``. This
client renders the conversation with the model's own chat template (tools included), generates,
and parses the tool calls the model writes in its template's format. Because it is an
``LLMClient``, chapter 05's ``rollout`` runs the open-weight model on the customer's environment
unchanged, with the same verifier as the frontier agents.

For training it keeps every turn it generated: the token ids of the prompt and of the reply,
which is what supervised fine-tuning and GRPO need. ``transformers`` is imported on first use;
the GPU path (``scripts/posttrain_gpu.py``) installs it, the CPU lessons do not need it.

Qwen3.5 writes a call as::

    <tool_call>
    <function=get_ticket>
    <parameter=ticket>
    T-48017
    </parameter>
    </function>
    </tool_call>
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from lab.clients.base import Block, Message, Response, Text, Tool, ToolCall, Usage
from lab.clients.local import chat_messages

CALL = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def parse_calls(text: str, start: int = 0) -> tuple[str, list[ToolCall]]:
    """The text before the first call and the calls, in the template's XML format."""
    calls = []
    for i, m in enumerate(CALL.finditer(text)):
        args: dict[str, Any] = {}
        for k, v in PARAM.findall(m.group(2)):
            v = v.strip()
            try:
                args[k] = json.loads(v) if re.fullmatch(r"-?\d+(\.\d+)?|true|false", v) else v
            except json.JSONDecodeError:
                args[k] = v
        calls.append(ToolCall(f"call_{start + i}", m.group(1), args))
    head = CALL.split(text)[0] if calls else text
    return THINK.sub("", head).strip(), calls


def hf_messages(messages: Sequence[Message], system: str | None) -> list[dict[str, Any]]:
    """Chat Completions messages, with tool arguments as dicts (the template iterates them)."""
    out = chat_messages(messages, system)
    for m in out:
        for c in m.get("tool_calls") or []:
            c["function"]["arguments"] = json.loads(c["function"]["arguments"])
    return out


def hf_tools(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": {"name": t.name, "description": t.description,
                                          "parameters": t.input_schema}}
        for t in tools
    ]  # fmt: skip


@dataclass
class Turn:
    prompt_ids: list[int]
    reply_ids: list[int]


@dataclass
class HFClient:
    """A local model as an ``LLMClient``. ``temperature`` 0 decodes greedily."""

    model: Any
    tokenizer: Any
    name: str = "local"
    temperature: float = 0.0
    thinking: bool = False
    provider: str = "local"
    turns: list[Turn] = field(default_factory=list)

    def render(self, messages, system, tools) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            hf_messages(messages, system), tools=hf_tools(tools) or None,
            add_generation_prompt=True, enable_thinking=self.thinking, tokenize=True,
        )  # fmt: skip
        return list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    def complete(
        self, messages: Sequence[Message], *, system: str | None = None,
        tools: Sequence[Tool] = (), max_tokens: int = 1024,
    ) -> Response:  # fmt: skip
        import torch

        prompt = self.render(messages, system, tools)
        t0 = time.perf_counter()
        x = torch.tensor([prompt], device=self.model.device)
        kw = {"do_sample": self.temperature > 0}
        if self.temperature > 0:
            kw["temperature"] = self.temperature
        with torch.no_grad():
            out = self.model.generate(x, max_new_tokens=max_tokens, **kw)
        reply = out[0, len(prompt) :].tolist()
        self.turns.append(Turn(prompt, reply))
        text = self.tokenizer.decode(reply, skip_special_tokens=True)
        head, calls = parse_calls(text, start=sum(len(t.reply_ids) for t in self.turns))
        blocks: list[Block] = ([Text(head)] if head else []) + list(calls)
        stop = "tool_use" if calls else ("end_turn" if len(reply) < max_tokens else "max_tokens")
        return Response(
            self.provider, self.name, tuple(blocks), stop, Usage(len(prompt), len(reply)),
            latency_s=time.perf_counter() - t0,
        )  # fmt: skip
