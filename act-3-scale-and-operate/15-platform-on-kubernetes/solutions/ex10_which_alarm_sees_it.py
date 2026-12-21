"""Exercise 15.10: which alarm sees the late tickets, the wait for the first token or the pace?

Two rules, read off each ticket's trace: some first token took longer than a second, or its tokens
came more slowly than one every 30 ms on average. The wait is what most dashboards show, but the
engine keeps accepting requests long after it has become too slow for a ten second ticket. The 30 ms
follow from the promise: ten seconds for a ticket of about 300 tokens leave 33 ms for each.
"""

from __future__ import annotations

from lab.core.stats import share
from lab.ops import examples, trace

LIMIT, FIRST, PACE = 10.0, 1.0, 0.030


def waited(t: trace.Trace) -> bool:
    return any(s.waiting > FIRST for s in t.spans)


def slow(t: trace.Trace) -> bool:
    return t.writing > PACE * sum(s.tokens - 1 for s in t.spans)


if __name__ == "__main__":
    caught = {}
    for scale in (32, 48):
        w = examples.window(scale)
        tickets = trace.traces(w["requests"], w["gateway"], "agent")
        late = [t for t in tickets if t.seconds > LIMIT]
        fine = [t for t in tickets if t.seconds <= LIMIT]
        print(f"x{scale}: {len(late)} of {len(tickets)} tickets late")
        for name, rule in (("first token over 1 s", waited), ("over 30 ms per token", slow)):
            hits, wrong = sum(map(rule, late)), sum(map(rule, fine))
            caught[scale, name] = hits, wrong
            first = next((t.spans[0].due for t in tickets if rule(t)), None)
            seen = f"catches {share(hits, len(late))}" if late else "nothing to catch"
            when = f", first on a ticket that came after {first:.0f} s" if first else ""
            print(f"  {name}: {seen}, {wrong} false{when}")
    assert caught[48, "over 30 ms per token"][0] > caught[48, "first token over 1 s"][0]
    assert caught[32, "over 30 ms per token"] == caught[32, "first token over 1 s"] == (0, 0)
