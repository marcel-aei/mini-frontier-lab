"""Start, stop and watch GPU runs at a provider (``lab.core.compute``: Nebius).

Called by the workflow "Train on GPU", which the owner of the project starts by hand for every
run. A launch prices the plan at the provider, refuses it if its worst case exceeds what
``--max-usd`` allows for less than ten minutes, gives the machine a deadline (its time limit
plus 15 minutes to upload) and the training loop a smaller time limit derived from the money.
Where the provider reports its price at launch, a price above the table in ``lab.core.cost``
stops the launch. ``--dry-run`` prints everything without starting.

    python scripts/gpu/ctl.py launch --plan smoke --max-usd 2 --dry-run
    python scripts/gpu/ctl.py stop          # delete every lab machine and cluster now
    python scripts/gpu/ctl.py watchdog      # delete machines and clusters past their deadline

Settings come from the environment, set by the workflow from repository variables and secrets:
NEBIUS_PROJECT_ID, NEBIUS_MACHINE_SA, NEBIUS_SUBNET_ID and a token in NEBIUS_TOKEN for the
machines; STORE_BUCKET (``s3://...``), STORE_ENDPOINT, STORE_ACCESS_KEY_ID and
STORE_SECRET_ACCESS_KEY for the bucket (``lab.core.store``). docs/gpu-providers.md lists them.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import shlex
import sys
import time
from dataclasses import replace
from pathlib import Path

from lab.core import compute, store
from lab.core.cost import machine_price


def plans() -> dict:
    """Every chapter's plans. Imported here because they need PyTorch: ``stop`` and ``watchdog``
    must work within seconds, with nothing installed but NumPy."""
    found: dict = {}
    for chapter in (
        "pretrain",
        "posttrain",
        "hardware",
        "serve",
        "infer",
        "improve",
    ):  # chapters 09, 10, 12 to 14 and 16
        # a build-session branch before that chapter has no plans for it
        with contextlib.suppress(ImportError, AttributeError):
            found |= importlib.import_module(f"lab.{chapter}.gpu").PLANS
    return found


DISK_GB = {
    "prep": 100,
    "smoke": 100,
    "sweep": 300,
    "main": 300,
    "evaluate": 300,
}  # GB; prep writes about 25
DISK_GB |= {
    "pt-smoke": 100,
    "pt-sft": 100,
    "pt-grpo": 100,
    "pt-eval": 100,
    "pt-align": 100,
}  # a 2B model and its checkpoints
DISK_GB |= {
    "hw-bench": 100,
    "hw-multi": 100,
    "sv-bench": 100,
    "ie-bench": 150,
    "si-probe": 150,
    "si-search": 150,
    "si-learn": 150,
}
failed = ""  # what went wrong with the clusters, reported after the machines are dealt with
UPLOAD_SECONDS = 900  # after the training loop's limit: results and the log to the store


def provider(name: str, preemptible: bool = False) -> compute.Provider:
    try:
        return compute.from_env(name, preemptible=preemptible)
    except ValueError as e:
        sys.exit(str(e))


def script(p: compute.Provider, settings: dict[str, str]) -> str:
    """The startup script: settings, the provider's way to delete the machine, then the body."""
    lines = ["#!/bin/bash"]
    lines += [f"export {k}={shlex.quote(v)}" for k, v in settings.items()]
    body = (Path(__file__).with_name("run.sh")).read_text()
    return "\n".join(lines) + "\n" + p.self_terminate() + body


def launch(a) -> None:
    p = provider(a.provider, preemptible=a.preemptible)
    from lab.pretrain.gpu import estimate, on_machine, seconds_for

    known = plans()
    if a.plan not in known:
        sys.exit(f"unknown plan {a.plan}: one of {', '.join(sorted(known))}")
    p.disk_gb = DISK_GB.get(a.plan, 100)
    plan = known[a.plan]
    plan = replace(plan, machine=p.machines.get(plan.machine, plan.machine))
    if a.machine:
        plan = on_machine(plan, a.machine, p.where)
    est = estimate(plan, p.where)
    print(json.dumps({"provider": p.name, **est}, indent=1))
    live = None if a.dry_run else p.price_now(plan.machine)
    if live is not None:
        table = machine_price(plan.machine, p.where)
        print(f"{p.name} asks {live:.2f} USD per hour now (table: {table:.2f})")
        if live > table + 1e-9:
            sys.exit(f"{p.name} asks more than lab.core.cost says: update the table first")
    max_seconds = seconds_for(a.max_usd, plan, p.where)
    if max_seconds < 600:
        sys.exit(f"{a.max_usd} USD buy less than ten minutes on {plan.machine}: not started")
    vm_hours = min(plan.hours, a.max_usd / est["usd_per_hour"])
    vm_seconds = int(vm_hours * 3600) + UPLOAD_SECONDS
    run_id = f"{a.plan}-{time.strftime('%Y%m%d-%H%M%S')}"
    deadline = time.time() + vm_seconds
    name = compute.instance_name(run_id, deadline)
    settings = {
        "PLAN": a.plan,
        "RUN": run_id,
        "REPO": os.environ.get("GITHUB_REPOSITORY", "marcel-aei/mini-frontier-lab"),
        "COMMIT": os.environ.get("GITHUB_SHA", "main"),
        "BUCKET": os.environ.get("STORE_BUCKET", ""),
        "MAXSEC": str(int(max_seconds)),
        "ARGS": a.args,
        "NAME": name,
        "DEADLINE": str(int(deadline)),
    }
    if not settings["BUCKET"] and not a.dry_run:
        sys.exit("STORE_BUCKET is not set: the results would be deleted with the machine")
    for var in store.S3_VARS:  # the machine reaches the bucket with the store's key
        if not os.environ.get(var) and not a.dry_run:
            sys.exit(f"{var} is not set: the machine could not reach the bucket")
        settings[var] = os.environ.get(var, "")
    if os.environ.get("STORE_REGION"):
        settings["STORE_REGION"] = os.environ["STORE_REGION"]
    settings.update(p.machine_env())
    print("run id:", run_id)
    print(
        f"machine {name}: deleted at the latest after {vm_hours:.2f} h plus 15 min; "
        f"training stops after {max_seconds / 3600:.2f} h; at most "
        f"{est['usd_per_hour'] * vm_seconds / 3600:.2f} USD"
        + (
            " at the on-demand price; the preemptible one is normally lower"
            if a.preemptible
            else ""
        )
    )
    text = script(p, settings)
    try:
        where = p.launch(name, plan.machine, text, vm_seconds, a.plan, dry_run=a.dry_run)
    except compute.CapacityError as e:
        sys.exit(f"{e}: try again later, on another machine or at another provider")
    if a.dry_run:
        print(where)
        return
    print(f"started in {where}; results: {settings['BUCKET']}/runs/{run_id}/")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(
                f"Started `{run_id}` at {p.name} ({where}), at most "
                f"{est['usd_per_hour'] * vm_seconds / 3600:.2f} USD.\n"
            )


def clusters(p: compute.Provider):
    """Chapter 15's clusters at the same provider."""
    from lab.ops.cluster import Nebius

    return Nebius(p.project, p.call)


def stop(a) -> None:
    p = provider(a.provider)
    delete_clusters(p, late_only=False)
    for i in p.instances():
        if i.name.startswith(compute.PREFIX):
            print(f"deleting {i.name} ({i.status}, {i.where})")
            p.terminate(i)


def delete_clusters(p: compute.Provider, late_only: bool) -> None:
    """The lab's clusters, or only those past their deadline. A provider that does not answer
    here must not keep the machines from being deleted, so the error is raised at the end."""
    global failed
    try:
        from lab.ops.cluster import past_deadline

        api = clusters(p)
        found = [c for c in api.clusters() if c.name.startswith(compute.PREFIX)]
        for c in past_deadline(found) if late_only else found:
            print(f"deleting cluster {c.name} ({c.state})")
            api.delete(c.id, seconds=420)
    except ImportError:  # a build-session branch before chapter 15 has no clusters
        pass
    except Exception as e:  # noqa: BLE001
        failed = f"clusters: {e}"


def watchdog(a) -> None:
    p = provider(a.provider)
    delete_clusters(p, late_only=True)
    late = compute.deadline_passed(p.instances())
    for i in late:
        print(f"past its deadline: deleting {i.name} ({i.status}, {i.where})")
        p.terminate(i)
    print(f"{len(late)} machine(s) past their deadline")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)
    for action in ("launch", "stop", "watchdog"):
        s = sub.add_parser(action)
        s.add_argument("--provider", default="nebius", choices=compute.PROVIDERS)
    s = sub.choices["launch"]
    s.add_argument("--plan", required=True, help="a plan of chapter 09, 10, 12, 13 or 14")
    s.add_argument("--max-usd", type=float, required=True)
    s.add_argument(
        "--machine",
        default="",
        help="another machine with the plan's GPU, or one the plan is also written for",
    )
    s.add_argument("--args", default="", help="extra arguments for scripts/pretrain_gpu.py")
    s.add_argument(
        "--preemptible",
        action="store_true",
        help="a preemptible machine at the price of the moment, when no regular one is free",
    )
    s.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    {"launch": launch, "stop": stop, "watchdog": watchdog}[a.action](a)
    if failed:
        sys.exit(failed)


if __name__ == "__main__":
    main()
