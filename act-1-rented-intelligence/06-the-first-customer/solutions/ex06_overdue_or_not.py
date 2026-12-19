"""Exercise 06.6: is the gate's failure tied to the contradiction, or to the missing slot?

Every visit failure of the gate is a ticket without a slot in time. If the cause were the missing
slot alone, the tickets that are not yet overdue would fail at the same rate as the overdue ones,
where D2 and the wording of D3 contradict each other. The chance that all of them pass at the
overdue rate ``q`` is ``(1 - q)^n``. Then: how many not-yet-due tickets without a slot does a test
need, run clean, to bound D2 alone below 1 percent?

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex06_overdue_or_not.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.handover import examples as ex
from lab.handover.requirement import runs_needed


def main() -> None:
    pooled = {"overdue": [0, 0], "not due": [0, 0]}
    for p in ex.PROVIDERS:
        split = ex.no_slot_split(p)
        print(f"{p:<10}" + "  ".join(f"{k} solved {share(*v)}" for k, v in split.items()))
        for k, (ok, n) in split.items():
            pooled[k][0] += ok
            pooled[k][1] += n
    (ok_o, n_o), (ok_n, n_n) = pooled["overdue"], pooled["not due"]
    q = (n_o - ok_o) / n_o
    chance = (1 - q) ** n_n
    print(
        f"\npooled: overdue failed {n_o - ok_o} of {n_o} (q = {q:.3f}), not due failed {n_n - ok_n} of {n_n}"
    )
    print(f"chance of {n_n} clean runs at the overdue rate: {chance:.4f}")
    need = runs_needed(0.99)
    print(f"to bound D2 alone below 1 percent: {need} clean tickets without a slot, not yet due")
    assert (n_o - ok_o, n_o, n_n - ok_n, n_n) == (12, 69, 0, 27)
    assert chance < 0.01
    assert need == 299


if __name__ == "__main__":
    main()
