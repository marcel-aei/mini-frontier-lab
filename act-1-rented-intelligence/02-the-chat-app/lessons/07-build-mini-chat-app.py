"""02.7 · Build session: a mini chat app.

The branch ``stage/02-the-chat-app`` builds ``lab.chat`` in seven commits. Check it out with
``make stage CHAPTER=02``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the scenarios and the cassettes. Red tests.
2. The conversation tree: append, edit, switch, path, JSON.
3. Ground truth: the seeded generator of long conversations and recall scoring.
4. The prompt layout: stable parts first, the time at the end, two Anthropic cache breakpoints.
5. Context strategies: window, compaction and memory, memoized per evicted prefix.
6. Streams: server-sent events of three providers, cancel, and a log to resume from.
7. ``ChatApp`` ties it together. The checkpoint is green.

This script is the acceptance run at the end: one app, the recorded scenarios of the chapter,
and the numbers the checkpoint asserts.

    uv run python act-1-rented-intelligence/02-the-chat-app/lessons/07-build-mini-chat-app.py

Without a key it replays ``data/fixtures/02``. With ``EXTERNAL_MODE=live`` and keys in ``.env``
the same code talks to the real APIs; recording everything costs under one dollar.

Exercise: keep memory across chats in a file, and delete one memory. Reference solution:
``solutions/ex07_memory_across_chats.py``.
"""

from __future__ import annotations

import statistics

from lab.chat import STRATEGIES
from lab.chat import examples as ex
from lab.core.config import get_settings


def show_tree() -> None:
    app = ex.run_tree(ex.chat_client("anthropic", "tree-anthropic"))
    print("Step 1: one tree, three branches\n")
    for leaf in app.tree.leaves():
        path = app.tree.messages(leaf)
        print(" -> ".join(m.text[:38].replace("\n", " ") for m in path[2:]))
    print(f"\nstored: {app.tree.stored_tokens()} tokens, active path: {app.tree.path_tokens()}\n")


def show_layout() -> None:
    print("Step 2: cached share of the prompt over eight turns\n")
    print(f"{'provider':<10} {'time at tail':>12} {'time at head':>12}")
    for provider in ex.PROVIDERS:
        shares = []
        for position in ("tail", "head"):
            rs = ex.run_layout(ex.chat_client(provider, f"layout-{position}-{provider}"), position)
            cached = sum(r.usage.cache_read_tokens for r in rs)
            shares.append(cached / sum(r.usage.prompt_tokens for r in rs))
        print(f"{provider:<10} {shares[0]:>12.0%} {shares[1]:>12.0%}")
    print()


def show_recall() -> None:
    print("Step 3: recall at half the token budget, 10 conversations of 100 turns\n")
    header = f"{'provider':<10} {'strategy':<8} {'recall':>6} {'prompt':>7} {'calls':>5} {'USD':>9}"
    print(header)
    print("-" * len(header))
    for provider in ex.PROVIDERS:
        for strategy in STRATEGIES:
            runs = ex.run_recall(
                ex.chat_client(provider, f"recall-{strategy}-{provider}"), strategy
            )
            recall = statistics.mean(a.recall for a in runs)
            prompt = statistics.mean(a.response.usage.prompt_tokens for a in runs)
            calls = statistics.mean(1 + len(a.housekeeping) for a in runs)
            usd = sum(a.response.cost_usd + sum(r.cost_usd for r in a.housekeeping) for a in runs)
            print(
                f"{provider:<10} {strategy:<8} {recall:>6.0%} {prompt:>7.0f} {calls:>5.1f} {usd:>9.5f}"
            )
            if strategy == "memory":
                fresh = statistics.mean(sum(a.new_session) / len(a.new_session) for a in runs)
                print(f"{'':<10} {'new chat':<8} {fresh:>6.0%}   (memory only, no history)")
    print("\nprompt: mean provider-reported prompt tokens of the question request;")
    print("calls: model calls per conversation, including summaries and memory extraction;")
    print("USD: the final question and the housekeeping calls of all 10 conversations, not every")
    print(
        "turn of a real chat (lesson 02.5 prices those). Recall: 80 questions per row, one = 1.25."
    )


def main() -> None:
    print(f"Mode: {get_settings().mode.value}\n")
    show_tree()
    show_layout()
    show_recall()


if __name__ == "__main__":
    main()
