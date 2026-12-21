"""Exercise 15.14: what saves the tickets, the limit for a connection or the memory of a failure?

A calculation on the recorded outage. The own engine answers as fast as it did in the drill; on top
of that, a request that tries the missing API first waits for the limit. Without a memory every
request does so, and a ticket pays once per turn. With it, only one request in five seconds does.
For the chat the limit decides: one try has to fit into a second. For the tickets the memory does.
"""

from __future__ import annotations

import numpy as np

from lab.ops import examples, trace
from lab.ops.pod.gateway import DOWN_SECONDS

LIMITS = (0.2, 0.5, 2.0, 5.0)
CHAT, TICKET = 1.0, 10.0  # seconds: the first token of a chat, the model time of a ticket


def tries(spans: list[trace.Span], limit: float, memory: bool) -> set[str]:
    """The requests that try the API. With a memory the next try comes ``DOWN_SECONDS`` after the
    last one has failed."""
    out, free = set(), -np.inf
    for s in sorted(spans, key=lambda s: s.due):
        if not memory or s.due >= free:
            out.add(s.id)
            free = s.due + limit + DOWN_SECONDS
    return out


if __name__ == "__main__":
    drills = []
    for w in examples.drilled("api"):
        begin, end = examples.outage(w)
        own = {x["id"] for x in w["gateway"] if x["to"] == "own" and x["tries"] == 1}
        caller = [
            x for x in w["requests"] if x["status"] == 200 and not x["id"].startswith("batch")
        ]
        # only tasks that lie in the outage as a whole and did not try the API themselves
        drills.append({cls: [t for t in trace.traces(caller, w["gateway"], cls)
                             if all(begin <= s.due < end and s.id in own for s in t.spans)]
                       for cls in ("chat", "agent")})  # fmt: skip
    shares = {}
    for memory in (False, True):
        print("one try in five seconds" if memory else "every request tries the API first")
        for limit in LIMITS:
            ok, n = {"chat": 0, "agent": 0}, {"chat": 0, "agent": 0}
            for d in drills:
                tried = tries([s for ts in d.values() for t in ts for s in t.spans], limit, memory)
                for cls, ts in d.items():
                    for t in ts:
                        paid = [limit * (s.id in tried) for s in t.spans]
                        late = (t.spans[0].waiting + paid[0] > CHAT if cls == "chat"
                                else t.seconds + sum(paid) > TICKET)  # fmt: skip
                        ok[cls], n[cls] = ok[cls] + (not late), n[cls] + 1
            shares[memory, limit] = {cls: ok[cls] / n[cls] for cls in n}
            print(
                f"  limit of {limit:g} s: chat {ok['chat']}/{n['chat']}, tickets {ok['agent']}/{n['agent']} in time"
            )
    assert shares[False, 0.5]["chat"] == 1 and shares[False, 2.0]["chat"] == 0
    assert shares[False, 5.0]["agent"] < 0.5 < shares[True, 5.0]["agent"]
