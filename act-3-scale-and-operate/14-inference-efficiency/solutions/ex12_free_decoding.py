"""Exercise 14.12: the most that faster decoding can bring with 64 requests in flight.

30 percent of the time goes into steps that only decode. If they took no time, the formula leaves
the other 70 percent: 1.44 times faster at most. The copying draft was 1.48 times faster, a little
beyond this bound. That is no contradiction: in the other steps a prompt is read while the rest of
the sequences decode, and their guesses are accepted there as well, so fewer of these steps are
needed too. The formula's split is a lower estimate of what a draft can reach.
"""

from __future__ import annotations

from lab.infer import examples as X
from lab.infer.gpu import IN_FLIGHT

if __name__ == "__main__":
    plain, copy = X.drafts("none"), X.drafts("ngram-3")
    for b in IN_FLIGHT:
        bound = 1 / (1 - plain[b].decode_share)
        real = copy[b].tokens_per_second / plain[b].tokens_per_second
        print(f"{b:2d} in flight: {plain[b].decode_share:.0%} of the time only decodes, "
              f"at most {bound:.2f}x by the formula, copying measured {real:.2f}x")  # fmt: skip
    assert 1 / (1 - plain[64].decode_share) < 1.5
