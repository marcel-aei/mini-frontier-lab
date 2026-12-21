"""Solution to exercise 04.11: from which length one loop over the queue is cheaper than one
loop per ticket, and what it gives up there.

One loop per ticket, started by code, is the queue of one of lesson 04.10. A loop that batches
reads the system prompt and the skill once for the whole queue, so it gets cheaper per ticket the
longer the queue; one loop per ticket pays them again for every ticket. Already at a queue of two
the loop over the queue is cheaper for every provider. What it gives up depends on the model:
Anthropic and OpenAI solve (almost) every ticket at every length, Gemini loses tickets as the
queue grows. The cheapest design that keeps every ticket right is therefore the long loop for
two providers and one loop per ticket for the third, a decision per model, measured.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex11_split_cost.py
"""

from __future__ import annotations

from lab.agent import deep
from lab.agent import examples as ex
from lab.core.stats import share


def per_ticket(runs, length):
    mine = [r for r in runs if r.length == length]
    tickets = sum(r.length for r in mine)
    return sum(r.cost_usd for r in mine) / tickets, sum(r.solved for r in mine), tickets


def main() -> None:
    for p in ex.PROVIDERS:
        runs = ex.queue_runs(p, "loop")
        single, *_ = per_ticket(runs, 1)
        cheaper = next(n for n in deep.LENGTHS if per_ticket(runs, n)[0] < single)
        usd, k, n = per_ticket(runs, cheaper)
        usd32, k32, n32 = per_ticket(runs, 32)
        print(
            f"{p:<10}one loop per ticket {single * 100:.3f} ct; the loop is cheaper from {cheaper} "
            f"tickets on ({usd * 100:.3f} ct, solved {share(k, n)}); at 32: {usd32 * 100:.3f} ct, "
            f"solved {share(k32, n32)}"
        )
        assert cheaper <= 4
        if p == "gemini":
            assert k32 < n32


if __name__ == "__main__":
    main()
