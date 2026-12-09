"""Solution to exercise 01.2: how fast old thinking fills the context.

A conversation of 10 turns. Every assistant turn thinks for about 400 tokens and answers with
about 40. We render the prompt for the next turn with the ChatML template and count tokens for
three policies: keep all thinking, keep only thinking after the last user question (the default
of Qwen3 and similar models), keep none.

    uv run python act-1-rented-intelligence/01-first-contact/solutions/ex02_thinking_in_context.py
"""

from __future__ import annotations

from lab.clients import Message, Text, Thinking
from lab.clients.fake import approx_tokens
from lab.clients.templates import render_chatml

TURNS = 10
THINKING = "Let me check the numbers again step by step. " * 36  # about 400 tokens
ANSWER = "Here is the short answer with the result you asked for. " * 3  # about 40 tokens


def conversation(turns: int) -> list[Message]:
    msgs: list[Message] = []
    for t in range(turns):
        msgs.append(Message.user(f"Question {t + 1}: what changed since the last answer?"))
        msgs.append(Message("assistant", (Thinking(THINKING), Text(ANSWER))))
    msgs.append(Message.user("Final question: summarize."))
    return msgs


def prompt_tokens(turns: int, policy: str) -> int:
    return approx_tokens(render_chatml(conversation(turns), keep_thinking=policy))


def main() -> None:
    print(f"{'turns':>5} {'all':>7} {'last':>7} {'none':>7}")
    for turns in (1, 2, 5, TURNS):
        row = {p: prompt_tokens(turns, p) for p in ("all", "last", "none")}
        print(f"{turns:>5} {row['all']:>7} {row['last']:>7} {row['none']:>7}")
    full, dropped = prompt_tokens(TURNS, "all"), prompt_tokens(TURNS, "last")
    print(
        f"\nAfter {TURNS} turns, keeping all thinking makes the prompt {full / dropped:.1f}x longer."
        "\nThe thinking of earlier turns has done its job: the answer it led to is still in the"
        "\ncontext. That is why chat templates drop it before the next user question."
    )
    assert full > 5 * dropped
    # Within the current turn (after the last user question) nothing is dropped.
    assert prompt_tokens(TURNS, "last") == prompt_tokens(TURNS, "none")


if __name__ == "__main__":
    main()
