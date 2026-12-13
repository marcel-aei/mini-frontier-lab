"""Exercise 10.4: which kind of request does GRPO improve, and does the token average change it?

Returns, in every seed: on the 290 return tickets GRPO gains 6.2, 3.4 and 3.4 points over the
distilled model, on the 340 visits -1.5 to +2.1, on the 370 escalation tickets less than one
point either way. Length does not explain it. The right answer to a return is `rma` or `note`,
two or three tokens; to a visit, a slot of nine or ten. The returns gain because they are where
the distilled model was wrong most often (199 of 290 right): GRPO's signal comes from cards on
which some samples are right and some wrong, and those are the cards it was unsure of. The
token average changes the size, not the pattern: returns +2.8 with DAPO's average, +8.3 with Dr.
GRPO's constant, each a single seed, so inside the spread of the unchanged run's seeds.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex04_length_and_kind.py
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
        assert g["rma"] == max(g.values())  # returns gain most in every seed
