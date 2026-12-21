"""Exercise 08.10: how much domain text a run reads before it predicts the customer well.

The runs log the loss on the first 48 windows of the customer's documents every 100 steps, so a
step is known only to the nearest hundred. Below 0.5 bits per byte: the run at 50 percent after
100 steps, at 20 percent after 200, at 5 percent after 500; the run without domain text never.
In domain tokens read, the three differ by at most a factor of two (about 100,000 to
200,000), while in steps they differ fivefold. What the loss on the customer's documents tracks is
how much domain text the model has read, not how long it has trained.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex10_domain_tokens_to_half_a_bit.py
"""

from __future__ import annotations

from lab.data import examples as ex

TOKENS_PER_STEP = 16 * 256


def main() -> None:
    reached = {}
    for r in ex.mix_records():
        rows = [row for row in r.log if "customer_bpb" in row]
        step = next((row["step"] for row in rows if row["customer_bpb"] < 0.5), None)
        reached[r.domain_share] = step
        if step is None:
            print(f"share {r.domain_share:>4.0%}: never below 0.5 bits per byte")
            continue
        domain = step * TOKENS_PER_STEP * r.domain_share
        print(f"share {r.domain_share:>4.0%}: step {step}, about {domain:,.0f} domain tokens read")
    assert reached[0.0] is None
    tokens = [s * TOKENS_PER_STEP * share for share, s in reached.items() if s]
    assert max(tokens) / min(tokens) < 2.5 and reached[0.05] / reached[0.5] >= 5


if __name__ == "__main__":
    main()
