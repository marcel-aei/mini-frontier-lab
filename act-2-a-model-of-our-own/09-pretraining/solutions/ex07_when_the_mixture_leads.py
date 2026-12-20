"""Exercise 09.7: from which step the mixture stays ahead in every seed.

The validation loss is logged every 100 steps on the same windows for all six runs. Early on the
mixture is behind: at step 100 it is worse than the dense model of the same seed in all three
seeds, while the router has not yet learned where to send the tokens. From step 700 on it is
ahead in every seed at every evaluation, and the gap grows towards the end. A comparison stopped
at 600 steps would have found no clear winner.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex07_when_the_mixture_leads.py
"""

from __future__ import annotations

from lab.pretrain import examples as ex


def main() -> None:
    gaps = []
    for i in range(3):
        steps, dense = ex.record(f"base-s{i}").evals("val_bpb")
        _, moe = ex.record(f"moe-s{i}").evals("val_bpb")
        gaps.append([m - d for d, m in zip(dense, moe)])
        print(f"seed {i}:", " ".join(f"{s}:{g:+.3f}" for s, g in zip(steps, gaps[-1])))
    ahead = [all(g[k] < 0 for g in gaps) for k in range(len(steps))]
    lead = next(steps[k] for k in range(len(steps)) if all(ahead[k:]))
    print(f"ahead in all three seeds at every evaluation from step {lead}")
    assert all(g[1] > 0 for g in gaps) and lead == 700


if __name__ == "__main__":
    main()
