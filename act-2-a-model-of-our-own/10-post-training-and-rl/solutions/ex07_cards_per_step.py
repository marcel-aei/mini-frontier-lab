"""Exercise 10.7: what dynamic sampling paid for its groups with signal.

Over the first 50 steps the run drew 4,050 cards, 81 per step, and dropped 80 percent of them;
over the last 50 it drew 137 per step and dropped 88 percent. The unchanged run draws 16 per step
throughout. Sampling took 1,054 seconds against the unchanged run's 147, about 907 seconds more,
and the run as a whole took 3,413 seconds against 2,393, 1,020 more: the extra sampling is 89
percent of the extra time. On the cards sampling is cheap, so this was affordable. On a GPU the
proportion turns around: there sampling is most of a step (lesson 10.14), and drawing five to ten
times as many episodes would multiply the cost of the run.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex07_cards_per_step.py
"""

from __future__ import annotations

from lab.posttrain import examples as ex


def cards_per_step(name: str = "grpo-dynamic") -> list[tuple[int, int, int]]:
    """Per evaluation interval: the last step, the cards drawn and the cards dropped in it."""
    rows = [r for r in ex.record(name).log if r.get("dropped") is not None]
    out, seen, step = [], 0, 0
    for r in rows:  # cards_seen adds up over the run, dropped counts one interval
        out.append((r["step"], r["cards_seen"] - seen, r["dropped"], r["step"] - step))
        seen, step = r["cards_seen"], r["step"]
    return [(s, drawn, gone) for s, drawn, gone, _ in out], [n for *_, n in out]


def seconds(name: str) -> tuple[float, float]:
    """Seconds spent sampling, and the whole run's seconds."""
    last = ex.record(name).log[-1]
    return last["sample_seconds"], last["seconds"]


if __name__ == "__main__":
    rows, steps = cards_per_step()
    for (step, drawn, gone), n in zip(rows, steps):
        print(f"up to step {step:3d}: {drawn / n:5.0f} cards per step, {gone / drawn:.0%} dropped")
    (s_dyn, t_dyn), (s_grpo, t_grpo) = seconds("grpo-dynamic"), seconds("grpo")
    print(f"sampling {s_dyn:,.0f} s against {s_grpo:,.0f} s; whole run {t_dyn:,.0f} s against {t_grpo:,.0f} s")  # fmt: skip
    share = (s_dyn - s_grpo) / (t_dyn - t_grpo)
    print(f"the extra sampling is {share:.0%} of the extra time")
    assert rows[-1][1] / steps[-1] > rows[0][1] / steps[0] and 0.5 < share < 1
