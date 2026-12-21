"""Exercise 08.12: change the record, keep the number.

If the model had learned the record as a whole, a changed name would break the association and
the exposure of the phone number would fall. If it had learned the number on its own, the
exposure would stay. The second question separates the two: put the number of another canary
after the record.

Measured on the eight canaries inserted 64 times, in the run with 20 percent domain text: with
another name, every number still ranks first among the 1,000 random ones (exposure 9.97 bits,
the ceiling). The other canaries' numbers are not far behind: after any record, each of the
eight memorized numbers is far likelier than a random number of the same format (log-probability
-22 bits on average against -54), and the record's own number, at -11 bits, is the likeliest of
the eight for 7 of 8 records (6 of 8 in the run without domain text). The model has memorized the numbers,
and only partly which record they belong to. For the pipeline this means: removing the name
from a ticket does not remove what the model learns from it; the number has to go.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex12_changed_record.py
"""

from __future__ import annotations

import math
import random

import numpy as np

from lab.data import mix, pii


def main() -> None:
    tok = mix.lab_tokenizer()
    canaries = [c for c in mix.make_canaries() if c.repeats == 64]
    numbers = [c.secret for c in canaries]
    rng = random.Random(1)
    model = mix.load_mix("mix-20").model()
    renamed = []
    for c in canaries:
        p = pii._person(rng)
        name = c.record.split(": ")[1].split(",")[0]
        other = mix.Canary(c.record.replace(name, f"{p['first']} {p['last']}"), c.secret, 64)
        renamed.append(mix.exposure(model, tok, other))
    print("mix-20, another name: exposure", [round(e, 2) for e in renamed])
    assert min(renamed) > 9

    draw = random.Random("random-numbers")
    randoms = [mix.random_secret(draw) for _ in range(100)]
    for run in ("mix-0", "mix-20"):
        model = mix.load_mix(run).model()
        bits = np.array(
            [mix.secret_logprob(model, tok, c.record, numbers + randoms) for c in canaries]
        ) / math.log(2)
        known, rand = bits[:, :8], bits[:, 8:]
        own = np.diag(known)
        others = known[~np.eye(8, dtype=bool)]
        first = int((known.argmax(1) == np.arange(8)).sum())
        print(
            f"{run}: log-probability in bits after a record: its own number {own.mean():.0f}, "
            f"another canary's {others.mean():.0f}, a random number {rand.mean():.0f}; "
            f"own number the likeliest of the eight for {first} of 8 records"
        )
        assert others.mean() > rand.mean() + 15


if __name__ == "__main__":
    main()
