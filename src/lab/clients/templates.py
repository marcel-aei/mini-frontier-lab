"""Chat-Templates: wie aus einer Liste von Nachrichten ein einziger Tokenstrom wird.

Ein Sprachmodell sieht keine Rollen, nur Tokens. Das Chat-Template fügt Spezialtokens ein,
die Rollenwechsel markieren. Das Modell hat im Post-Training gelernt, nach
``<|im_start|>assistant`` als Assistent weiterzuschreiben.

Hier zwei verbreitete offene Formate. Die Formate der geschlossenen APIs sind nicht
öffentlich, funktionieren aber nach demselben Prinzip.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from lab.clients.base import Message, Text, Thinking, Tool, ToolCall, ToolResult

CHATML_SPECIAL = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
LLAMA3_SPECIAL = (
    "<|begin_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
)


def _render_blocks(m: Message, *, keep_thinking: bool) -> str:
    parts: list[str] = []
    for b in m.content:
        match b:
            case Thinking(text=t) if keep_thinking:
                parts.append(f"<think>\n{t}\n</think>\n")
            case Text(text=t):
                parts.append(t)
            case ToolCall(name=n, arguments=a):
                call = json.dumps({"name": n, "arguments": a}, ensure_ascii=False)
                parts.append(f"<tool_call>\n{call}\n</tool_call>")
            case ToolResult(content=c):
                parts.append(f"<tool_response>\n{c}\n</tool_response>")
    return "".join(parts)


def render_chatml(
    messages: Sequence[Message],
    *,
    system: str | None = None,
    tools: Sequence[Tool] = (),
    add_generation_prompt: bool = True,
    keep_thinking: str = "last",
) -> str:
    """ChatML wie bei Qwen. ``keep_thinking``: 'all', 'last' (nur seit der letzten Nutzerfrage) oder 'none'.

    Viele offene Reasoning-Modelle entfernen Thinking aus früheren Turns, damit der Kontext
    nicht mit altem Nachdenken vollläuft.
    """
    out: list[str] = []
    sys_text = system or ""
    if tools:
        specs = "\n".join(
            json.dumps(
                {"name": t.name, "description": t.description, "parameters": t.input_schema},
                ensure_ascii=False,
            )
            for t in tools
        )
        sys_text += f"\n\n# Tools\n<tools>\n{specs}\n</tools>"
    if sys_text:
        out.append(f"<|im_start|>system\n{sys_text.strip()}<|im_end|>\n")
    # Thinking bleibt nur nach der letzten echten Nutzerfrage erhalten (wie bei Qwen3).
    last_query = max(
        (
            i
            for i, m in enumerate(messages)
            if m.role == "user" and any(isinstance(b, Text) for b in m.content)
        ),
        default=-1,
    )
    for i, m in enumerate(messages):
        keep = keep_thinking == "all" or (keep_thinking == "last" and i > last_query)
        role = "tool" if any(isinstance(b, ToolResult) for b in m.content) else m.role
        out.append(f"<|im_start|>{role}\n{_render_blocks(m, keep_thinking=keep)}<|im_end|>\n")
    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
    return "".join(out)


def render_llama3(
    messages: Sequence[Message], *, system: str | None = None, add_generation_prompt: bool = True
) -> str:
    """Das Format der Llama-3-Familie: Header-Tokens statt Rollen-Tokens."""
    out = ["<|begin_of_text|>"]
    if system:
        out.append(f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>")
    for m in messages:
        text = _render_blocks(m, keep_thinking=False)
        out.append(f"<|start_header_id|>{m.role}<|end_header_id|>\n\n{text}<|eot_id|>")
    if add_generation_prompt:
        out.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    return "".join(out)


def split_special(rendered: str, special: Sequence[str]) -> list[tuple[str, bool]]:
    """Zerlegt einen gerenderten Prompt in (Stück, ist_spezialtoken). Praktisch zum Einfärben."""
    pieces: list[tuple[str, bool]] = []
    i = 0
    while i < len(rendered):
        hit = next((s for s in special if rendered.startswith(s, i)), None)
        if hit:
            pieces.append((hit, True))
            i += len(hit)
            continue
        j = i
        while j < len(rendered) and not any(rendered.startswith(s, j) for s in special):
            j += 1
        pieces.append((rendered[i:j], False))
        i = j
    return pieces
