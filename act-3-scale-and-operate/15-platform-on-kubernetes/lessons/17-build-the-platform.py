"""15.17 · Build session: a platform that starts, routes, warns and bills.

The branch ``stage/15-platform-on-kubernetes`` builds ``lab.ops`` in five commits. Check it out
with ``make stage CHAPTER=15``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the manifests, and the recordings of the rented
   clusters. Red tests.
2. The cluster: an order that code can check before it is sent, the guards that keep data in the
   EU, and the stages of a cold start read from what Kubernetes notes.
3. The gateway: a rule per class, a budget for repeated requests, a replica chosen by the prompt's
   beginning, and the night's job that rents the GPU and gives it back.
4. The operation: error budgets and their alarms, the number of requests a canary needs, the
   autoscaler's rule and a simulated fleet that follows it.
5. The load generator, the bill and its split, and the readout of the recordings. The checkpoint
   is green.

This script is the acceptance run at the end: three orders against the guards, one outage through
the real gateway, the alarms on a failed hour, and the bill of a working day.

    uv run python act-3-scale-and-operate/15-platform-on-kubernetes/lessons/17-build-the-platform.py

Everything runs on a CPU. The measurements on rented clusters need the workflow *Train on GPU* with
the action ``cluster`` (`docs/gpu-providers.md`); the workflow *Rehearse the cluster* plays the
same program on a local cluster, with a stand-in for the engine.

Exercise: ``lab.ops.routes.route`` looks up a class in ``ALLOWED`` and gives a class without a rule
to a person. Predict, before running anything, what a new class "invoice" would do during an
outage if ``route`` treated unknown classes like the chat, and which test turns red. Then change it
and run ``tests/test_ops.py``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from lab.ops import budget, canary, cluster, costs, examples
from lab.ops.fakes import Door, Place
from lab.serve import traffic


def show_orders() -> None:
    print("Step 2: orders that are checked before they are sent, and a measured cold start\n")
    for region in ("eu-north1", "eu-north2", "us-central1"):
        wrong = cluster.check(cluster.ClusterSpec(region=region))
        print(f"  {region:12s} {'; '.join(wrong) or 'ordered'}")
    first = examples.gpu(examples.BRINGUP)["starts"][0]
    print(f"\n  from the order to the first token: {first['seconds']:.0f} s")
    for stage, seconds in first["stages"].items():
        print(f"    {stage:14s} {seconds:6.0f} s")


def show_outage() -> None:
    print("\nStep 3: a hundred requests of each class, first with a GPU, then without\n")
    for name, own in (("with a GPU", Place("own")), ("without", None)):
        api = Place("api")
        door, ends = Door(own, api), Counter()
        for i in range(100):
            ends["batch", door.ask(f"batch {i}", "batch", left=3600)] += 1
            ends["chat", door.ask(f"chat {i}", "chat", clean=True)] += 1
        print(f"  {name:11s}", ", ".join(f"{c}: {n} {to}" for (c, to), n in ends.items()))
        assert not any(p.startswith("batch") for p in api.seen)
        for server in (door, api, *([own] if own else [])):
            server.close()


def show_alarms() -> None:
    print("\nStep 4: an hour in which everything fails, and a worse model\n")
    month = 20 * budget.expected_month()
    missed = np.zeros_like(month)
    begin = 24 * 60 + 10 * 60  # Tuesday at ten, at twenty times the customer's load
    missed[begin : begin + 60] = month[begin : begin + 60]
    spent = budget.used(missed, month, 0.99, month.sum())
    print(f"  the hour uses {spent:.0%} of four weeks' budget at 99 percent")
    for alarm in budget.ALARMS:
        at = budget.rings(missed, month, 0.99, alarm)
        when = "stays silent" if at is None else f"rings after {at - begin + 1} minutes"
        print(f"  {alarm.name:7s} {when}{', and wakes somebody' if alarm.wakes and at else ''}")
    print("  (the longer windows hold the empty night before: a few minutes are a large share)")
    print(
        f"  requests per version until a loss from 44 to 40 percent shows: {canary.needed(0.44, 0.40):,}"
    )


def show_bill() -> None:
    print("\nStep 5: the bill of a working day, and who pays it (calculation)\n")
    use = costs.teams(traffic.day())
    less = use | {"installers": replace(use["installers"], replies=0, gpu_seconds=0.0)}
    print(f"  {costs.platform_usd(use.values()):.2f} USD")
    for name, rule in (("per token", costs.by_tokens), ("by cause", costs.by_cause)):
        now, then = rule(use), rule(less)
        print(f"  {name:10s}", ", ".join(f"{t} {usd:.2f}" for t, usd in now.items()),
              f"\n{'':12s} the shop on a day without batches: {then['shop']:.2f}")  # fmt: skip


if __name__ == "__main__":
    show_orders()
    show_outage()
    show_alarms()
    show_bill()
