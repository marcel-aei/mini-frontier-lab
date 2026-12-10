"""Exercise 06.4: how long a pilot must run to see a rare case, and what the team's errors show.

A case with share s among a workflow's tickets appears in n tickets a binomial number of times.
The smallest n with P(at least 5) >= 0.95 is the pilot size for that case. Then, from the recorded
pilot: of the tickets the team got wrong, how many did the agent get right, so that the shadow
comparison would have caught them?

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex04_pilot_size.py
"""

from __future__ import annotations

from lab.handover import examples as ex
from lab.handover.requirement import binom_cdf


def tickets_for(share: float, times: int = 5, confidence: float = 0.95) -> int:
    n = times
    while 1 - binom_cdf(times - 1, n, share) < confidence:
        n += 1
    return n


def main() -> None:
    n2, n05 = tickets_for(0.02), tickets_for(0.005)
    print(f"a case of 2% needs {n2} tickets of its workflow, a case of 0.5% needs {n05}")
    assert 400 < n2 < 600 and 3.5 < n05 / n2 < 4.5
    for p in ex.PROVIDERS:
        cs = ex.comparisons(p)
        team = [c for c in cs if c.verdict in ("team wrong", "both wrong")]
        caught = sum(c.verdict == "team wrong" for c in team)
        print(f"{p:<10}team wrong on {len(team)} tickets, the agent right on {caught} of them")
        assert caught <= len(team)


if __name__ == "__main__":
    main()
