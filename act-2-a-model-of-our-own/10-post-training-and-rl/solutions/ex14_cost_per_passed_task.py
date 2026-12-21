"""Exercise 10.14: what a passed task costs.

Dividing the cost per episode by pass@1 charges each model for its failures too. A passed task
costs GPT 0.11 cents, Haiku 0.34 and Gemini Flash-Lite 1.03; the trained model 13.1 cents, the
distilled model 162 and the released model 1,311. On this measure the trained model is about 38
times dearer than Haiku, 118 times dearer than GPT and 13 times dearer than Gemini Flash-Lite,
more than per episode (18, 54 and 10 times), because it also fails more often. GRPO lowered the
cost per passed task twelvefold against the distilled model, by passing twice as often and by
writing shorter answers; neither brought it near the API models on this machine at this load.
All of it is a calculation from recorded seconds and today's prices.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex14_cost_per_passed_task.py
"""

from __future__ import annotations

from lab.posttrain import examples as ex


def per_passed_task() -> dict[str, tuple[float, float, float]]:
    """Per model: cents per episode, pass@1 and cents per passed task."""
    out = {}
    for p in ex.PROVIDERS:
        k, n = ex.successes(ex.frontier_trials(p))
        out[p] = (ex.frontier_usd_per_episode(p) * 100, k / n)
    for s in ex.STAGES:
        k, n = ex.successes(ex.open_trials(s))
        out[f"Qwen {s}"] = (ex.usd_per_episode(s) * 100, k / n)
    return {m: (c, p, c / p) for m, (c, p) in out.items()}


if __name__ == "__main__":
    rows = per_passed_task()
    for model, (c, p, per) in rows.items():
        print(f"{model:15s} {c:6.2f} cents per episode, pass@1 {p:.0%}, {per:8.2f} cents per passed task")  # fmt: skip
    ours = rows["Qwen GRPO"]
    for p in ex.PROVIDERS:
        print(f"Qwen GRPO against {p:9s}: {ours[2] / rows[p][2]:5.1f}x per passed task, {ours[0] / rows[p][0]:5.1f}x per episode")  # fmt: skip
    assert all(ours[2] / rows[p][2] > ours[0] / rows[p][0] > 1 for p in ex.PROVIDERS)
