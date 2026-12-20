"""Exercise 08.11: which of the customer's documents the mixture predicts best.

The obvious prediction follows from lesson 08.9: policies and workflow descriptions are the
same text in every company, the contamination check finds all of their 13-grams in the domain
text, so their loss should be lowest; bulletins and tickets are mostly facts and should be
highest.

Measured, on the rest of the text (the tokens without a digit), the run with 20 percent domain
text orders them the other way round: manuals 0.03 bits per byte, bulletins 0.05, tickets 0.34,
policies 1.07, workflows 1.75. Without domain text the order is the obvious one (policies 1.81,
workflows 1.91, tickets 2.52). The reason is lesson 08.7: deduplication left 42 of 360 policies
and 4 of 160 workflow descriptions, so the run read them a few dozen times, while it read
1,200 manuals and 1,600 tickets. That a held-out document's sentences occur in the training
text (coverage) says nothing about how often the model read them. The facts follow the same
order, from 1.49 bits per byte in the manuals to 4.00 in the workflows.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex11_by_kind.py
"""

from __future__ import annotations

import torch

from lab.customer import make_customer
from lab.data import mix
from lab.data.web import CUSTOMER_SEED


def by_kind(run: str) -> dict[str, dict]:
    tok, model = mix.lab_tokenizer(), mix.load_mix(run).model()
    docs = make_customer(CUSTOMER_SEED).documents
    out = {}
    for kind in ("policy", "workflow", "manual", "bulletin", "ticket"):
        data = torch.tensor(tok.encode("\n\n".join(d.text for d in docs if d.kind == kind)))
        out[kind] = mix.loss_on_digits(model, tok, data, 256)  # whole windows, as in the runs
    return out


def main() -> None:
    for run in ("mix-0", "mix-20"):
        rows = by_kind(run)
        print(run)
        for kind, r in sorted(rows.items(), key=lambda kv: kv[1]["other_bpb"]):
            print(
                f"  {kind:>8}: rest {r['other_bpb']:.3f}, facts {r['digit_bpb']:.2f} bits per byte"
                f" ({r['bytes']:,} bytes, {r['digit_bytes']:,} in tokens with a digit)"
            )
    rows = by_kind("mix-20")
    order = sorted(rows, key=lambda k: rows[k]["other_bpb"])
    assert order[0] == "manual" and set(order[-2:]) == {"policy", "workflow"}


if __name__ == "__main__":
    main()
