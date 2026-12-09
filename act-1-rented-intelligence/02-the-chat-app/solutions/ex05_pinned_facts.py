"""Solution to exercise 02.5: a fifth strategy without model calls, pinning.

``Pinning`` drops old messages like the sliding window, but keeps every evicted user message
that looks like a statement about the user ("I live in ...", "My cat is called ..."). A regular
expression decides, no model is called. Recall is measured with the oracle reader of
``lab.chat.conversations``, which answers from whatever text is in the context; it is the
ceiling a perfect model would reach with that context.

    uv run python act-1-rented-intelligence/02-the-chat-app/solutions/ex05_pinned_facts.py
"""

from __future__ import annotations

import re
import statistics

from lab.chat import ContextStrategy, Window
from lab.chat import examples as ex
from lab.chat.conversations import oracle_answer
from lab.clients import Message

STATEMENT = re.compile(
    r"\b(?:I|I'm|My|my|Our|our|mine)\b[^.?!]*\b(?:is|are|live|work|moved|changed|was)\b"
)


class Pinning(ContextStrategy):
    def __init__(self, budget: int) -> None:
        super().__init__(budget=budget, name="pinning")

    def initial_state(self) -> list[str]:
        return []

    def evict(self, state: list[str], evicted) -> list[str]:
        pinned = [m.text for m in evicted if m.role == "user" and STATEMENT.search(m.text)]
        return state + pinned

    def notes(self, state: list[str]) -> str:
        return "Earlier statements of the user:\n" + "\n".join(state) if state else ""


def oracle_recall(make) -> tuple[float, float]:
    """Mean oracle recall and context size, with a budget of half of each conversation."""
    recalls, tokens = [], []
    for conv in ex.recall_conversations():
        strategy: ContextStrategy = make(ex.budget_for(conv))
        msgs = conv.messages() + [Message.user(conv.question_prompt())]
        ctx = strategy.view(msgs)
        text = ctx.notes + "\n" + "\n".join(m.text for m in ctx.messages)
        correct = conv.score(oracle_answer(text, conv.question_prompt()))
        recalls.append(sum(correct) / len(correct))
        tokens.append(ctx.tokens / conv.tokens)
    return statistics.mean(recalls), statistics.mean(tokens)


def main() -> None:
    print(f"{ex.RECALL_N} conversations, budget: half of each conversation")
    results = {}
    for name, make in (("window", Window), ("pinning", Pinning)):
        results[name] = oracle_recall(make)
        recall, share = results[name]
        print(f"{name:<8} oracle recall {recall:5.0%}   context {share:4.0%} of the full history")
    print(
        "\nPinning keeps the facts here because the generator states them in a fixed form. A"
        "\nregular expression cannot tell a fact from a remark such as 'my starter is hungry';"
        "\nthe model-written summary and memory filter by meaning."
    )
    assert results["pinning"][0] > results["window"][0] + 0.3
    assert results["pinning"][1] <= 0.55


if __name__ == "__main__":
    main()
