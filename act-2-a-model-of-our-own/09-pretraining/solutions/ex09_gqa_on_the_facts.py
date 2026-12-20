"""Exercise 09.9: does the smaller cache cost the facts?

On the digits of the customer's documents, where the models are weakest, GQA is 0.022 bits per
byte worse than full attention with seed 0 and 0.024 better with seed 1. The two seeds of full
attention differ by 0.007, the three seeds of the mixture by up to 0.09 on the same bytes: the
facts are the noisiest number of the chapter, and GQA's differences on them go both ways. No cost
of GQA on the facts can be seen at this scale.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex09_gqa_on_the_facts.py
"""

from __future__ import annotations

from lab.pretrain import examples as ex


def digits(name: str) -> float:
    return ex.record(name).final["customer_digits"]["digit_bpb"]


def main() -> None:
    diffs = []
    for i in range(2):
        mha, gqa = digits(f"base-s{i}"), digits(f"attn-gqa-s{i}")
        diffs.append(gqa - mha)
        print(f"seed {i}: full attention {mha:.3f}, GQA {gqa:.3f}, difference {gqa - mha:+.3f}")
    print(f"full attention, seed 1 - seed 0: {digits('base-s1') - digits('base-s0'):+.3f}")
    assert min(diffs) < 0 < max(diffs) and max(abs(d) for d in diffs) < 0.03


if __name__ == "__main__":
    main()
