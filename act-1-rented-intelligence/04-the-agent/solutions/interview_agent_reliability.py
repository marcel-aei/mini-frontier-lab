"""Reference solution to the interview exercise of chapter 04 (without AI).

The task, as in the chapter README:

1. An agent solves a task with probability 0.9 on each trial, independently. What is pass^8?
2. On a second eval, half of the tasks are always solved and the other half with probability 0.8.
   What are pass@1 and pass^8, and why do they differ from 1.?
3. A task was run 10 times and succeeded 8 times. Estimate pass@4 and pass^4 without bias.
4. The customer runs the agent on 1,000 tickets a day and accepts at most one wrong action a
   day. Which success rate per ticket does that require, and how many runs without a failure
   show it with 95 percent confidence?
5. A crash after a tool call and before the journal entry repeats the call on resume. With a
   crash rate of 1 in 2,000 steps, 4 writes per task and 30 percent of each write step spent in
   that window, how many repeated writes a day come from 1,000 tasks, and what removes them?

Answers by hand: 1. 0.9^8 = 0.43. 2. pass@1 = 0.9 again, pass^8 = 0.5 + 0.5 x 0.8^8 = 0.58: the
failures concentrate on half of the tasks. 3. pass@4 = 1 - C(2,4)/C(10,4) = 1, pass^4 =
C(8,4)/C(10,4) = 70/210 = 0.33. 4. A failure rate of at most 0.1 percent; with zero failures the
rule of three needs n = 3 / 0.001 = 3,000 runs. 5. 1,000 x 4 x 0.3 / 2,000 = 0.6 repeated writes
a day, about one every two days; idempotency keys per call remove them, a smaller window only
reduces them.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/interview_agent_reliability.py
"""

from __future__ import annotations

from math import comb

from lab.agent.metrics import pass_at_k, pass_hat_k
from lab.core.stats import wilson


def main() -> None:
    p8 = 0.9**8
    print(f"1. pass^8 with p = 0.9 independent: {p8:.2f}")
    assert round(p8, 2) == 0.43

    mixed = 0.5 * 1.0 + 0.5 * 0.8**8
    print(
        f"2. pass@1 = {0.5 + 0.5 * 0.8:.1f}, pass^8 = {mixed:.2f} (failures on half of the tasks)"
    )
    assert round(mixed, 2) == 0.58

    at4, hat4 = pass_at_k(10, 8, 4), pass_hat_k(10, 8, 4)
    print(f"3. n = 10, c = 8: pass@4 = {at4:.2f}, pass^4 = {comb(8, 4)}/{comb(10, 4)} = {hat4:.2f}")
    assert at4 == 1.0 and round(hat4, 2) == 0.33

    target = 1 / 1000
    n = round(3 / target)
    upper = 1 - wilson(n, n)[0]
    print(
        f"4. failure rate <= {target:.1%}; zero failures in {n} runs: rule of three; "
        f"the Wilson interval gives an upper bound of {upper:.2%} (it is not exact at the edge)"
    )
    assert n == 3000

    repeated = 1000 * 4 * 0.3 / 2000
    print(f"5. repeated writes per day: {repeated:.1f}; idempotency keys per call remove them")
    assert repeated == 0.6


if __name__ == "__main__":
    main()
