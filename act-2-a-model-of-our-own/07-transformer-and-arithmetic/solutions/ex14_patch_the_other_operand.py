"""Exercise 07.14: corrupt a instead of b. Does the same circuit carry it?

Run the patching of lesson 07.14 with corrupted runs that change a, and compare the restored
shares with those for b, component by component.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex14_patch_the_other_operand.py
"""

from __future__ import annotations

from lab.model import examples as ex
from lab.model.interp import patching


def main() -> None:
    model, run, _ = ex.grok_model()
    b = {p.component: p.restored for p in patching(model, run.task, operand=1)}
    a = {p.component: p.restored for p in patching(model, run.task, operand=0)}
    for comp in b:
        other = comp.replace("of b", "of a")
        print(f"{comp:<34} b {b[comp]:6.2f}   a {a[other]:6.2f}")
    assert a["attention output at ="] >= 0.95 and a["neurons of all key frequencies"] >= 0.9
    assert abs(a["MLP output at a and b"]) <= 0.02


if __name__ == "__main__":
    main()
