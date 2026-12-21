"""Exercise 09.2: how forgiving each optimizer is about its learning rate.

In the recorded sweep Muon stays within 0.04 bits per byte of its best over four rates, a factor
of eight from 0.00125 to 0.01; AdamW stays within that over two, 0.001 and 0.002, and is 0.15
worse at twice its best rate. Even Muon's worst rate in the sweep, 0.08, sixteen times its best,
ends below AdamW at its best. A comparison at one shared rate would have measured mostly where
that rate falls on each optimizer's curve.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex02_rate_tolerance.py
"""

from __future__ import annotations

from lab.pretrain import examples as ex


def main() -> None:
    sweep = ex.optimizer_sweep()
    best = {name: min(ex.final_bpb(r) for _, r in rows) for name, rows in sweep.items()}
    within = {}
    for name, rows in sweep.items():
        gaps = {lr: ex.final_bpb(r) - best[name] for lr, r in rows}
        within[name] = [lr for lr, gap in gaps.items() if gap <= 0.04]
        print(
            f"{name:>5}: best {best[name]:.3f};",
            ", ".join(f"{lr}: +{g:.3f}" for lr, g in gaps.items()),
        )
        print(f"       within 0.04 of the best: {within[name]}")
    worst_muon = max(ex.final_bpb(r) for _, r in sweep["Muon"])
    print(f"Muon's worst rate {worst_muon:.3f} against AdamW's best {best['AdamW']:.3f}")
    assert len(within["Muon"]) == 4 and len(within["AdamW"]) == 2
    assert worst_muon < best["AdamW"]


if __name__ == "__main__":
    main()
