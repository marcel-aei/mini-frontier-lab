"""Exercise 15.16: the platform's price per batch that the model really solves (a calculation).

The bill of the installers is what the day costs without the chat and the tickets at the API. The
share of solved batches comes from chapter 14's evaluation, on tasks with three to ten tickets; that
the customer's own batches are as hard is an assumption.
"""

from __future__ import annotations

from lab.core.stats import wilson
from lab.infer import examples as X
from lab.ops import costs
from lab.serve import traffic

if __name__ == "__main__":
    day = traffic.day()
    batches = len({r.task for r in day if r.cls == "batch"})
    seen = [e["passed"] for e in X.episodes("bf16") if e["level"] > 1]
    solved, (low, high) = sum(seen) / len(seen), wilson(sum(seen), len(seen))
    team = costs.teams(day)["installers"]
    bill, night = costs.platform_usd([team]), costs.night(team.gpu_seconds).usd

    def cents(usd: float, rate: float) -> float:
        return 100 * usd / (batches * rate)

    print(f"{batches} batches a day for {bill:.2f} USD, {100 * bill / batches:.2f} cents each")
    print(f"solved {sum(seen)} of {len(seen)}: {cents(bill, solved):.2f} cents per solved batch "
          f"({cents(bill, high):.2f} to {cents(bill, low):.2f})")  # fmt: skip
    better, cheaper = cents(bill, 2 * solved), cents(bill - night / 2, solved)
    print(f"twice as many solved: {better:.2f} cents; a night at half the price: {cheaper:.2f}")
    left = round(batches * (1 - solved))
    print(f"{left} batches a day are left for a person")
    assert better < cheaper
