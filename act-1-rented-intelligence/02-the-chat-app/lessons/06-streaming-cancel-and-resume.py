"""02.6 · Streaming: Cancel and Resume.

A chat app shows the first words of an answer long before the last one exists. This program
streams the same question from three providers, measures time to first token and tokens per
second from the recorded server-sent events, then cancels one answer halfway and resumes a
dropped connection from the server's log.

    uv run python act-1-rented-intelligence/02-the-chat-app/lessons/06-streaming-cancel-and-resume.py

Without a key it replays ``data/fixtures/02/stream-*.json``, with the recorded arrival times.
With ``EXTERNAL_MODE=live`` and keys in ``.env`` it streams from the real APIs (cost: well below
one cent).

Exercise: cancel at 40 percent and estimate the cost of the partial answer, then read the full
answer with a client that drops twice. Reference solution: ``solutions/ex06_cancel_and_resume.py``.
"""

from __future__ import annotations

from lab.chat import StreamLog
from lab.chat import examples as ex
from lab.chat.resume import read_with_reconnects
from lab.clients import Message
from lab.clients.streaming import stream
from lab.core.config import get_settings


def events(provider: str):
    client = ex.chat_client(provider, f"stream-{provider}")
    return stream(client, [Message.user(ex.STREAM_PROMPT)], system=ex.INSTRUCTIONS)


def measure() -> dict:
    print("Step 1: the same answer as a stream from three providers\n")
    header = f"{'provider':<10} {'events':>6} {'TTFT':>7} {'total':>7} {'out tok':>7} {'tok/s':>6}"
    print(header)
    print("-" * len(header))
    results = {}
    for provider in ex.PROVIDERS:
        result = ex.run_stream(ex.chat_client(provider, f"stream-{provider}"))
        usage = result.response.usage
        total = result.deltas[-1].t
        rate = usage.output_tokens / max(total - result.ttft_s, 1e-9)
        print(
            f"{provider:<10} {len(result.deltas):>6} {result.ttft_s:>6.2f}s {total:>6.2f}s "
            f"{usage.output_tokens:>7} {rate:>6.0f}"
        )
        results[provider] = result
    print(
        "\nTTFT is what the user feels as waiting; everything after it arrives while they read."
        "\nOutput tokens include thinking, if the model thought before answering."
        "\nOne stream per provider: single measurements that vary from request to request.\n"
    )
    return results


def cancel_and_resume() -> None:
    print("Step 2: cancel halfway\n")
    full = StreamLog()
    full.pump(events("anthropic"))
    half = len(full.deltas) // 2
    cancelled = StreamLog()
    cancelled.pump(events("anthropic"), cancel_at=half)
    print(f"status: {cancelled.status}, kept {len(cancelled.text)} of {len(full.text)} characters")
    print(f"partial answer ends with: ...{cancelled.text[-60:]!r}")
    print("No usage event arrived: the app stores the partial text and estimates its tokens.\n")

    print("Step 3: a client that loses its connection twice\n")
    text, connections = read_with_reconnects(full, drops=[8, 12])
    print(f"connections: {connections}, text identical to the full answer: {text == full.text}")
    print("The model was called once; the reconnecting client only read the log again.")


def main() -> None:
    print(f"Mode: {get_settings().mode.value}\n")
    measure()
    cancel_and_resume()


if __name__ == "__main__":
    main()
