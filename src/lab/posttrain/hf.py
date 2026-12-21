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
    raise NotImplementedError


def hf_messages(messages: Sequence[Message], system: str | None) -> list[dict[str, Any]]:
    """Chat Completions messages, with tool arguments as dicts (the template iterates them)."""
    raise NotImplementedError


def hf_tools(tools: Sequence[Tool]) -> list[dict[str, Any]]:
    raise NotImplementedError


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
        raise NotImplementedError

    def complete(
        self, messages: Sequence[Message], *, system: str | None = None,
        tools: Sequence[Tool] = (), max_tokens: int = 1024,
    ) -> Response:  # fmt: skip
        raise NotImplementedError
