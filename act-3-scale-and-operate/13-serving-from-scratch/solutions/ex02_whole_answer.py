"""Exercise 13.2: how long does an 80-token chat answer take at the bounds, and how many of
chapter 03's API answers took longer?

At the bounds the first token comes after 1 second and each of the other 79 after 50 ms more:
4.95 seconds for the whole answer. The API's complete answers took a median of 1.2 to 1.6
seconds, and only one of the 80 took longer than 4.95 seconds. The objective allows the own
model to finish an answer three times later than the API usually does, because the reader sees
the first words after a second and reads more slowly than the tokens arrive.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex02_whole_answer.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.serve import examples as X


def whole_answer(tokens: int = 80) -> float:
    chat = X.OBJECTIVES["chat"]
    return chat.ttft + (tokens - 1) * chat.tpot


if __name__ == "__main__":
    bound = whole_answer()
    seconds = [s for v in X.api_chat_seconds().values() for s in v]
    slower = sum(s > bound for s in seconds)
    print(f"an 80-token answer at the bounds: {bound:.2f} s")
    print(f"API answers that took longer: {share(slower, len(seconds))}")
    assert abs(bound - 4.95) < 1e-9 and slower <= 2
