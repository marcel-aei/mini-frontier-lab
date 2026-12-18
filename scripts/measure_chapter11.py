"""Print chapter 11's measurements of the decision model on chapter 05's recorded episodes.

    uv run python scripts/measure_chapter11.py [--own gemini]

No model is called: everything replays chapter 05's cassettes. ``--own`` names the provider
whose episodes stand in for the own model in the router table.
"""

from __future__ import annotations

import argparse

from lab.decision import examples as X
from lab.decision import router as R
from lab.decision.bands import pipeline, summary
from lab.decision.features import AFTER
from lab.decision.model import DecisionModel
from lab.decision.residency import CHANNELS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--own", default=X.STAND_IN)
    args = ap.parse_args()

    rows, y, groups, _ = X.judge_table()
    revised = X.revision()
    print(f"episodes {len(y)}, verifier passes {int(y.sum())}\n\n== judge ==")
    contenders = {"decision model, trace features": X.judge_probabilities()}
    for j in X.E.PROVIDERS:
        contenders[f"LLM judge {j}, evidence"] = X.llm_probabilities(j)
        contenders[f"decision model + LLM judge {j}"] = X.judge_probabilities(j)
    for name, p in contenders.items():
        print(f"{name:40s} {X.scores(p, y, groups)}")

    print("\nweights of the decision model, trace features (log-odds per standard deviation):")
    for k, w in DecisionModel(AFTER).fit(rows, y).weights().items():
        print(f"  {k:24s} {w:+.2f}")

    print(f"\n== bands (targets {X.TARGETS}) ==")
    bands = {"decision model, trace features": X.judge_bands()[1]}
    for j in X.E.PROVIDERS:
        bands[f"LLM judge {j}, evidence"] = X.llm_bands(j)
        bands[f"decision model + LLM judge {j}"] = X.judge_bands(j)[1]
    for name, b in bands.items():
        print(name)
        for band, (n, _, s) in summary(b, y).items():
            print(f"  {band:9s} n={n:3d}  verifier pass {s}")
        print(f"  pipeline: {pipeline(b, y, revised)}")

    print(f"\n== router: {args.own} as the own model, {X.FRONTIER} as the API ==")
    t = X.router_table(args.own)
    p = X.router_probabilities(t)
    print(X.scores(p, t.own_right, t.tasks))
    points = [(f"{q.threshold:4.2f}", q) for q in
              R.curve(p, t.own_right, t.api_right, t.own_usd, t.api_usd)]  # fmt: skip
    points.append(("oracle", R.oracle(t.own_right, t.api_right, t.own_usd, t.api_usd)))
    for label, q in points:
        print(f"  {label:>6s}: right {q.success}/{q.n}, to API {q.to_api}, {q.usd:.3f} USD")

    print(f"\n== residency: {args.own} as the own model, router threshold {X.ROUTE_THRESHOLD} ==")
    d = X.deployment(args.own)
    print("judge bands on the own model's deployed runs:")
    for band, (n, _, s) in summary(d.band, d.own_right).items():
        print(f"  {band:9s} n={n:3d}  verifier pass {s}")
    for channel in CHANNELS:
        print(f"channel {channel}:")
        for o in X.residency(channel, args.own):
            print(f"  {o}")
    print("tickets, every router threshold:")
    for t, outcomes in X.residency_curve("tickets", args.own).items():
        for o in outcomes:
            print(f"  {t:4.2f} {o}")


if __name__ == "__main__":
    main()
