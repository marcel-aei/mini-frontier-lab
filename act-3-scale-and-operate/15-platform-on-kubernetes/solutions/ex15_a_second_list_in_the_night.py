"""Exercise 15.15: a fourth department joins the night's job.

Its list is as long as a third of the installers' batches. The GPU has to start anyway, so the
platform pays only for the work; the start is now shared by two, and the small nodes by four.
"""

from __future__ import annotations

from lab.ops import costs
from lab.serve import traffic

if __name__ == "__main__":
    before = costs.teams(traffic.day())
    lists = before["installers"]
    guest = costs.Team(replies=lists.replies // 3, gpu_seconds=lists.gpu_seconds / 3)
    after = before | {"finance": guest}
    rise = costs.platform_usd(after.values()) - costs.platform_usd(before.values())
    old, new = costs.by_cause(before), costs.by_cause(after)
    work = costs.night(guest.gpu_seconds).usd - costs.night(0).usd
    print(f"the bill rises by {rise:.2f} USD: the newcomer's work and nothing else")
    for name, usd in new.items():
        print(f"{name:11s} {old.get(name, 0.0):5.2f} -> {usd:5.2f} USD")
    # its work, half of a start and an empty node, a quarter of the small nodes
    parts = work, costs.night(0).usd / 2, costs.small_nodes() / 4
    print("the newcomer pays", " + ".join(f"{p:.2f}" for p in parts))

    assert abs(rise - work) < 1e-9
    assert abs(new["finance"] - sum(parts)) < 1e-9
    assert all(new[name] < old[name] for name in old)  # everybody else pays less than before
    # the installers gain most: they no longer pay the start alone
    assert max(old, key=lambda n: old[n] - new[n]) == "installers"
    # and joining is cheaper than a platform of its own
    assert new["finance"] < costs.platform_usd([guest])
