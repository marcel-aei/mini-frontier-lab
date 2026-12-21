"""Start, stop and watch GPU runs at a provider (``lab.core.compute``: GCP or Nebius).

Called by the workflow "Train on GPU", which the owner of the project starts by hand for every
run. A launch prices the plan at the provider, refuses it if its worst case exceeds what
``--max-usd`` allows for less than ten minutes, gives the machine a deadline (its time limit
plus 15 minutes to upload) and the training loop a smaller time limit derived from the money.
Where the provider reports its price at launch, a price above the table in ``lab.core.cost``
stops the launch. ``--dry-run`` prints everything without starting.

    python scripts/gpu/ctl.py launch --provider gcp --plan smoke --max-usd 1 --dry-run
    python scripts/gpu/ctl.py stop --provider gcp          # delete every lab machine now
    python scripts/gpu/ctl.py watchdog --provider gcp      # delete machines past their deadline

Settings come from the environment, set by the workflow from repository variables and secrets:
GCP_PROJECT, GCP_REGION, GCP_BUCKET, GCP_TRAINER_SA for GCP; NEBIUS_PROJECT_ID,
NEBIUS_MACHINE_SA, NEBIUS_SUBNET_ID and a token in NEBIUS_TOKEN for Nebius; and for a machine
outside GCP STORE_ENDPOINT, STORE_ACCESS_KEY_ID, STORE_SECRET_ACCESS_KEY to reach the bucket
(``lab.core.store``). docs/gpu-providers.md lists them.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

from lab.core import compute
from lab.core.cost import machine_price

try:
    from lab.pretrain.gpu import PLANS, at, estimate, on_machine, seconds_for
except ImportError:  # the plans arrive with chapter 09's code
    sys.exit("lab.pretrain.gpu is missing: start the workflow from the branch of chapter 09")
try:  # chapter 10's plans (pt-*): post-training an open-weight model
    from lab.posttrain.gpu import PLANS as POSTTRAIN_PLANS

    PLANS = {**PLANS, **POSTTRAIN_PLANS}
except ImportError:
    pass
try:  # chapter 12's plans (hw-*): measurements of the hardware
    from lab.hardware.gpu import PLANS as HARDWARE_PLANS

    PLANS = {**PLANS, **HARDWARE_PLANS}
except ImportError:
    pass

try:  # chapter 13's plans (sv-*): measurements of serving
    from lab.serve.gpu import PLANS as SERVING_PLANS

    PLANS = {**PLANS, **SERVING_PLANS}
except ImportError:
    pass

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
DISK_GB |= {"hw-bench": 100, "hw-multi": 100, "sv-bench": 100}
UPLOAD_SECONDS = 900  # after the training loop's limit: results and the log to the store


def provider(name: str, spot: bool = True, preemptible: bool = False) -> compute.Provider:
    try:
        return compute.from_env(name, spot=spot, preemptible=preemptible)
    except ValueError as e:
        sys.exit(str(e))


def script(p: compute.Provider, settings: dict[str, str]) -> str:
    """The startup script: settings, the provider's way to delete the machine, then the body."""
    lines = ["#!/bin/bash"]
    lines += [f"export {k}={shlex.quote(v)}" for k, v in settings.items()]
    body = (Path(__file__).with_name("run.sh")).read_text()
    return "\n".join(lines) + "\n" + p.self_terminate() + body


def launch(a) -> None:
    if a.preemptible and a.provider != "nebius":
        sys.exit("--preemptible is for Nebius; GCP rents Spot unless --standard")
    p = provider(a.provider, spot=not a.standard, preemptible=a.preemptible)
    p.disk_gb = DISK_GB.get(a.plan, 100)
    plan = at(PLANS[a.plan], p.where)
    if a.machine:
        plan = on_machine(plan, a.machine, p.where)
    est = estimate(plan, p.where, spot=p.spot)
    print(json.dumps({"provider": p.name, **est}, indent=1))
    live = None if a.dry_run else p.price_now(plan.machine)
    if live is not None:
        table = machine_price(plan.machine, p.where, spot=p.spot)
        print(f"{p.name} asks {live:.2f} USD per hour now (table: {table:.2f})")
        if live > table + 1e-9:
            sys.exit(f"{p.name} asks more than lab.core.cost says: update the table first")
    max_seconds = seconds_for(a.max_usd, plan, p.where, spot=p.spot)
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
        "BUCKET": os.environ.get("GCP_BUCKET", ""),
        "MAXSEC": str(int(max_seconds)),
        "ARGS": a.args,
        "NAME": name,
        "DEADLINE": str(int(deadline)),
    }
    if not p.native_store:  # outside GCP the machine reaches the bucket with the store's key
        for var in ("STORE_ENDPOINT", "STORE_ACCESS_KEY_ID", "STORE_SECRET_ACCESS_KEY"):
            if not os.environ.get(var) and settings["BUCKET"] and not a.dry_run:
                sys.exit(f"{var} is not set: a machine outside GCP cannot reach the bucket")
            settings[var] = os.environ.get(var, "")
    settings.update(p.machine_env())
    print("run id:", run_id)
    print(
        f"machine {name}: deleted at the latest after {vm_hours:.2f} h plus 15 min; "
        f"training stops after {max_seconds / 3600:.2f} h; at most "
        f"{est['usd_per_hour'] * vm_seconds / 3600:.2f} USD"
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


def stop(a) -> None:
    p = provider(a.provider)
    for i in p.instances():
        if i.name.startswith(compute.PREFIX):
            print(f"deleting {i.name} ({i.status}, {i.where})")
            p.terminate(i)


def watchdog(a) -> None:
    p = provider(a.provider)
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
        s.add_argument("--provider", required=True, choices=compute.PROVIDERS)
    s = sub.choices["launch"]
    s.add_argument("--plan", required=True, choices=sorted(PLANS))
    s.add_argument("--max-usd", type=float, required=True)
    s.add_argument("--machine", default="", help="another machine with the plan's GPU")
    s.add_argument("--args", default="", help="extra arguments for scripts/pretrain_gpu.py")
    s.add_argument(
        "--standard",
        action="store_true",
        help="GCP: on demand instead of Spot (Nebius: on demand unless --preemptible)",
    )
    s.add_argument(
        "--preemptible",
        action="store_true",
        help="Nebius: a preemptible machine at the spot price, when no regular one is free",
    )
    s.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    {"launch": launch, "stop": stop, "watchdog": watchdog}[a.action](a)


if __name__ == "__main__":
    main()
