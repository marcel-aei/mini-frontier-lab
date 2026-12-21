"""Exercise 06.10: a queue for the installer imports instead of refusals above their quota.

The interactive tenants (chat app, search, support agent) keep their quotas and are served first.
What they leave of the account's capacity in a minute drains the queue of the installer imports,
which arrive at 9:00 and 14:00 with 1,500 requests of 9,000 tokens each. A calculation on the
assumed day of lesson 06.10, without the runaway.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex10_batch_lane.py
"""

from __future__ import annotations

from lab.gateway import examples as gx
from lab.gateway.quota import share_minutes

BATCH = "partner-batches"


def drain(demand: dict[str, list[float]]) -> tuple[list[float], dict[str, tuple[float, float]]]:
    """The queue's length at the end of every minute, and what the other tenants got."""
    others = {t: d for t, d in demand.items() if t != BATCH}
    served = share_minutes(others, gx.CAPACITY, gx.QUOTAS)
    queue, lengths = 0.0, []
    for m in range(len(demand[BATCH])):
        used = sum(min(d[m], gx.QUOTAS[t]) for t, d in others.items())
        queue += demand[BATCH][m]
        queue -= min(queue, max(0.0, gx.CAPACITY - used))
        lengths.append(queue)
    return lengths, served


def done_at(lengths: list[float], start: int) -> int:
    return next(m for m in range(start + 10, len(lengths)) if lengths[m] == 0)


def main() -> None:
    lengths, served = drain(gx.demand(runaway=False))
    for t, (s, n) in served.items():
        print(f"{t:<15} served {s / n:.1%}")
        assert s >= 0.999 * n
    for start in (9 * 60, 14 * 60):
        end = done_at(lengths, start)
        print(
            f"import at {start // 60}:00 done at {end // 60}:{end % 60:02d}, after {end - start} minutes"
        )
        assert 30 < end - start < 120
    assert lengths[-1] == 0


if __name__ == "__main__":
    main()
