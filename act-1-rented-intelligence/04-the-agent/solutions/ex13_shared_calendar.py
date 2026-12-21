"""Solution to exercise 04.13: four workers and one technician calendar.

The visit tickets are left out of the queues of lesson 04.10 for a reason: they share the
calendar. The customer's rule is first come, first served: the tickets are handled in the order
of the queue, and each gets the earliest free slot within its plan's response time, or is
escalated. One agent that works through the queue does exactly that.

Here every worker is a perfect agent (an oracle), so every difference comes from running them
side by side. A worker reads its ticket (one to three reads, as real agents differ), lists the
free slots, and books the earliest one it saw. When another worker took that slot in the
meantime, the backend refuses; the worker lists again and books the next one. The workers take
turns step by step (``multi.interleave``), in an order that changes with how many reads each
needs. No model is called; the shares are measured over seeded interleavings.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex13_shared_calendar.py
"""

from __future__ import annotations

import random

from lab.agent import make_backend, make_tasks
from lab.agent.backend import BackendError
from lab.agent.multi import interleave
from lab.core.stats import share
from lab.customer import make_customer

WORKERS = 4
RUNS = 1000


def earliest(backend, task):
    hours = backend.response_hours(task.account.plan)
    free = [s for s in backend.free_slots() if s.hours_from_now <= hours]
    return free[0].id if free else None


def play(customer, queue, order) -> tuple[dict[str, tuple], int]:
    """Outcome per ticket and the number of refused bookings, for one order of the steps."""
    backend = make_backend(customer, 0, {t.ticket: t.account for t in queue}, set(queue[0].taken))
    seen: dict[int, str | None] = {}
    conflicts = 0
    for worker, step in order:
        task = queue[worker]
        if step == "list":
            seen[worker] = earliest(backend, task)
        elif step == "book":
            slot = seen[worker]
            while slot is not None:
                try:
                    backend.book_visit(task.ticket, slot)
                    break
                except BackendError:
                    conflicts += 1
                    slot = earliest(backend, task)
            if slot is None:
                backend.escalate(task.ticket)
    outcome = {
        t.ticket: tuple(k for k in backend.consequential() if k[1] == t.ticket) for t in queue
    }
    return outcome, conflicts


def main() -> None:
    customer = make_customer(0)
    visits = [t for t in make_tasks(customer) if t.kind == "visit"]
    rng = random.Random(0)
    differs = with_conflict = 0
    for _ in range(RUNS):
        queue = rng.sample(visits, WORKERS)
        steps = [["read"] * rng.randint(1, 3) + ["list", "book"] for _ in queue]
        sequential = [(w, s) for w, worker_steps in enumerate(steps) for s in worker_steps]
        want, none = play(customer, queue, sequential)
        got, conflicts = play(customer, queue, interleave(steps))
        assert none == 0, "one agent working in order never meets a taken slot"
        differs += got != want
        with_conflict += conflicts > 0
    print(f"{WORKERS} workers on one calendar, {RUNS} seeded interleavings of oracle agents")
    print(f"  runs with a refused booking:            {share(with_conflict, RUNS)}")
    print(f"  runs not first come, first served:      {share(differs, RUNS)}")
    assert with_conflict > 0 and differs > 0


if __name__ == "__main__":
    main()
