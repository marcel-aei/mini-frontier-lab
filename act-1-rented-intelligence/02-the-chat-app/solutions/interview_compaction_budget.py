"""Reference solution to the interview exercise of chapter 02: compaction for a token budget.

The task: a chat assistant may send at most B = 7,800 tokens of history per request. A turn is a
user message of u = 100 tokens and an answer of a = 300 tokens. When the history would exceed B,
the oldest turns are replaced by a summary of s = 200 tokens, and the newest messages are kept,
starting at a user message, so that they fill at most half the budget. Each compaction is one
extra model call.

1. In which turn does the first compaction happen, and how many whole turns stay verbatim?
2. How often does the app compact in a conversation of 100 turns?
3. How many history tokens does a request send on average, compared with the full history?

The answer by hand. Without a summary the history grows by u + a = 400 tokens per turn. After 19
turns it holds 7,600 tokens; the question of turn 20 still fits (7,700), its answer does not
(8,000). The cut keeps whole turns, the current one included, within B/2 = 3,900 tokens: 9 turns,
3,600 tokens, plus the summary. From then on the context grows again by 400 tokens per turn from
3,800 and is cut whenever the next message would pass B. The script steps through the messages at
that level of detail, then checks the result against ``lab.chat.context``, whose strategies do the
same with real messages. All numbers are calculations, not measurements.

    uv run python act-1-rented-intelligence/02-the-chat-app/solutions/interview_compaction_budget.py
"""

from __future__ import annotations

from lab.chat import ContextStrategy
from lab.chat.context import message_tokens
from lab.clients import Message

B, U, A, SUMMARY, KEEP, TURNS = 7800, 100, 300, 200, 0.5, 100


def by_hand() -> tuple[int, int, list[int], float]:
    """First compaction turn, whole turns kept by it, compaction turns, mean history per request."""
    limit = int(KEEP * B)
    notes, kept, cuts, sent, turns_kept = 0, 0, [], [], []
    for turn in range(1, TURNS + 1):
        for size in (U, A):
            if notes + kept + size > B:
                # keep the newest messages from a user message on, the new one included
                if size == U:
                    whole = (limit - U) // (U + A)
                    kept = whole * (U + A)
                else:
                    whole = limit // (U + A) - 1  # the current turn counts as one of them
                    kept = whole * (U + A) + U
                notes = SUMMARY
                cuts.append(turn)
                turns_kept.append(whole + (size == A))
            kept += size
            if size == U:
                sent.append(notes + kept)  # the request for this turn's answer
    return cuts[0], turns_kept[0], cuts, sum(sent) / len(sent)


class FixedSummary(ContextStrategy):
    """Compaction with a summary of fixed length instead of a model call."""

    def __init__(self) -> None:
        super().__init__(budget=B, keep=KEEP, name="fixed-summary")

    def initial_state(self) -> str:
        return ""

    def evict(self, state: str, evicted) -> str:
        return "x" * (4 * SUMMARY)  # approx_tokens counts 4 bytes per token

    def notes(self, state: str) -> str:
        return state


def with_library() -> tuple[list[int], float]:
    """The same conversation through ``ContextStrategy.fit``: compaction turns, mean history."""
    strategy = FixedSummary()
    messages: list[Message] = []
    cuts, sent, start = [], [], 0
    for turn in range(1, TURNS + 1):
        messages.append(Message.user("u" * (4 * U)))
        context = strategy.view(messages)
        sent.append(message_tokens(context.messages) + (SUMMARY if context.notes else 0))
        messages.append(Message.assistant("a" * (4 * A)))
        new_start, _ = strategy.fit(messages)
        if new_start != start:
            cuts.append(turn)
            start = new_start
    return cuts, sum(sent) / len(sent)


def main() -> None:
    first, tail, cuts, mean = by_hand()
    lib_cuts, lib_mean = with_library()
    assert cuts == lib_cuts, (cuts, lib_cuts)
    assert abs(mean - lib_mean) < 1e-9, (mean, lib_mean)
    assert first == 20 and tail == 9

    full = sum((t - 1) * (U + A) + U for t in range(1, TURNS + 1)) / TURNS
    print(f"B={B}, u={U}, a={A}, summary={SUMMARY}, keep={KEEP} (calculation)")
    print(f"  first compaction in turn {first}, {tail} whole turns stay verbatim")
    print(f"  {len(cuts)} compactions in {TURNS} turns, in turns {cuts}")
    print(f"  history per request: {mean:,.0f} tokens on average, full history {full:,.0f}")
    print(f"  so compaction sends {mean / full:.0%} of the full history's input")


if __name__ == "__main__":
    main()
