"""Solution to exercise 02.6: cancel at 40 percent, then a client that drops twice.

Part 1: the server stops the stream after 40 percent of the events. The partial answer stays in
the log. No final usage event arrives, so the cost of the partial answer has to be estimated
from its text.

Part 2: an uninterrupted stream, read by a client that loses its connection after 10 and after
25 events and reconnects with the id of the last event it saw. The text must equal the full
answer, without a second model call.

    uv run python act-1-rented-intelligence/02-the-chat-app/solutions/ex06_cancel_and_resume.py
"""

from __future__ import annotations

from lab.chat import StreamLog
from lab.chat import examples as ex
from lab.chat.resume import read_with_reconnects
from lab.clients import Message
from lab.clients.fake import approx_tokens
from lab.clients.recorder import load_cassette
from lab.clients.streaming import stream
from lab.core.config import FIXTURES_DIR
from lab.core.cost import PRICES


def events(provider: str):
    client = ex.chat_client(provider, f"stream-{provider}")
    return stream(client, [Message.user(ex.STREAM_PROMPT)], system=ex.INSTRUCTIONS)


def main() -> None:
    provider = "anthropic"
    full = StreamLog()
    full.pump(events(provider))
    assert full.status == "done" and full.response is not None

    cut = int(0.4 * len(full.deltas))
    partial = StreamLog()
    partial.pump(events(provider), cancel_at=cut)
    estimate = approx_tokens(partial.text)
    price = PRICES[full.response.model].output
    print(f"Cancelled after {cut} of {len(full.deltas)} events: {len(partial.text)} characters")
    print(f"Estimated output tokens: {estimate}, about {estimate * price / 1e6 * 100:.4f} ct")
    print(f"Full answer: {full.response.usage.output_tokens} output tokens reported")
    assert partial.status == "cancelled" and full.text.startswith(partial.text)

    text, connections = read_with_reconnects(full, drops=[10, 15])
    recorded = load_cassette(FIXTURES_DIR / "02" / f"stream-{provider}.json")["interactions"]
    print(f"\nReconnecting client: {connections} connections, text identical: {text == full.text}")
    print(f"Model calls: {len(recorded)} (the log is read three times)")
    assert text == full.text and connections == 3 and len(recorded) == 1


if __name__ == "__main__":
    main()
