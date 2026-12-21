"""Exercise 10.6: which kind of request does GRPO improve, and does the token average change it?

Visits, in every seed: on the 330 visit tickets GRPO gains 10.0 points over the distilled model in
all three seeds, on the 362 escalation tickets 4.4 to 7.2, on the 308 returns 0.0 to 3.2. Length
does not explain it, at least not as a handicap: the right answer to a visit is a slot of nine or
ten tokens, to a return `rma` or `note`, two or three, and the long answers gain most. Nor does
the start: the returns were the distilled model's weakest kind (227 of 308 right, against 290 of
330 visits), and gain least. GRPO learns from cards on which some samples are right and some
wrong; a return decided by comparing two numbers the model cannot compare is wrong in every
sample, and gives no signal (exercise 10.5). The token average changes the size, not the
pattern: returns -0.3 with DAPO's average, +1.6 with Dr. GRPO's constant, each a single seed,
inside the spread of the unchanged run's seeds.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex06_length_and_kind.py
"""

from __future__ import annotations

from lab.posttrain import examples as ex


def gains(run: str, start: str = "sft-anthropic") -> dict[str, float]:
    """Change in success per kind of request, from the distilled model to ``run``, in points."""
    a, b = ex.by_kind(start), ex.by_kind(run)
    return {k: 100 * (b[k][0] / b[k][1] - a[k][0] / a[k][1]) for k in a}


if __name__ == "__main__":
    for run in ("grpo", "grpo-s1", "grpo-s2", "grpo-token", "grpo-constant"):
        print(f"{run:14s}", {k: f"{v:+.1f}" for k, v in gains(run).items()})
    print("n per kind:", {k: n for k, (_, n) in ex.by_kind("grpo").items()})
    for run in ("grpo", "grpo-s1", "grpo-s2"):
        g = gains(run)
        assert g["visit"] == max(g.values())  # visits gain most in every seed
        assert g["rma"] == min(g.values())  # returns, the weakest kind, least
