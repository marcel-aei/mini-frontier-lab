"""Exercise 10.4: which kind of request does GRPO improve, and does the token average change it?

RESULT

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
