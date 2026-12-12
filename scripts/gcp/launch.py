"""Start one GPU run on GCP: a Spot VM (or, with ``--standard``, an on-demand VM when Spot
capacity is out) that runs a plan of ``lab.pretrain.gpu`` and deletes itself.

Called by the workflow "Train on GCP", which the owner of the project starts by hand for every
run. The VM gets a hard time limit (``--max-run-duration``, after which GCP deletes it), the
training loop a smaller one derived from ``--max-usd``, and the run refuses to start if the
plan's worst case costs more than ``--max-usd``. ``--dry-run`` prints the estimate and the
command without creating anything.

    python scripts/gcp/launch.py --plan smoke --max-usd 2 --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

try:
    from lab.pretrain.gpu import PLANS, estimate, on_machine, seconds_for
except ImportError:  # the plans arrive with chapter 09's code
    sys.exit("lab.pretrain.gpu is missing: start the workflow from the branch of chapter 09")
try:  # chapter 10's plans (pt-*): post-training an open-weight model
    from lab.posttrain.gpu import PLANS as POSTTRAIN_PLANS

    PLANS = {**PLANS, **POSTTRAIN_PLANS}
except ImportError:
    pass

IMAGE_FAMILY = "common-cu129-ubuntu-2404-nvidia-580"
IMAGE_PROJECT = "deeplearning-platform-release"
ZONES = {
    "europe-west4": ["europe-west4-a", "europe-west4-b", "europe-west4-c"],
    "us-central1": ["us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"],
}
ACCELERATOR = {"g2-standard-8": "nvidia-l4", "g2-standard-4": "nvidia-l4"}  # a2/a3 include theirs
DISK_GB = {"prep": 100, "smoke": 100, "sweep": 300, "main": 300}  # GB; prep writes about 25
DISK_GB |= {"pt-smoke": 100, "pt-sft": 100, "pt-grpo": 100}  # a 2B model and its checkpoints


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", required=True, choices=sorted(PLANS))
    p.add_argument("--max-usd", type=float, required=True)
    p.add_argument("--project", default=os.environ.get("GCP_PROJECT"))
    p.add_argument("--region", default=os.environ.get("GCP_REGION", "europe-west4"))
    p.add_argument("--bucket", default=os.environ.get("GCP_BUCKET"))
    p.add_argument("--service-account", default=os.environ.get("GCP_TRAINER_SA"))
    p.add_argument(
        "--repo", default=os.environ.get("GITHUB_REPOSITORY", "marcel-aei/mini-frontier-lab")
    )
    p.add_argument("--commit", default=os.environ.get("GITHUB_SHA"))
    p.add_argument(
        "--machine", default="", help="another machine of the plan's GPU, e.g. a3-highgpu-2g"
    )
    p.add_argument("--args", default="", help="extra arguments for scripts/pretrain_gpu.py")
    p.add_argument(
        "--standard",
        action="store_true",
        help="an on-demand VM at the on-demand price, when no zone has Spot capacity",
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    plan = PLANS[a.plan]
    if a.machine:
        plan = on_machine(plan, a.machine, a.region)
    est = estimate(plan, a.region, spot=not a.standard)
    print(json.dumps(est, indent=1))
    if est["max_usd"] > a.max_usd:
        hours = a.max_usd / est["usd_per_hour"]
        print(
            f"the plan may run {plan.hours} h, {est['max_usd']} USD; the limit of {a.max_usd} USD "
            f"cuts the training loop to {hours:.2f} h"
        )
    max_seconds = seconds_for(a.max_usd, plan, a.region, spot=not a.standard)
    if max_seconds < 600:
        sys.exit(f"{a.max_usd} USD buy less than ten minutes on {plan.machine}: not started")
    vm_hours = min(plan.hours, a.max_usd / est["usd_per_hour"])
    run_id = f"{a.plan}-{time.strftime('%Y%m%d-%H%M%S')}"
    metadata = {
        "plan": a.plan,
        "run-id": run_id,
        "repo": a.repo,
        "commit": a.commit or "main",
        "bucket": a.bucket or "",
        "max-seconds": str(int(max_seconds)),
    }
    startup = Path(__file__).with_name("startup.sh")
    base = [
        "gcloud",
        "compute",
        "instances",
        "create",
        f"lab-{run_id}",
        f"--project={a.project}",
        f"--machine-type={plan.machine}",
        "--provisioning-model=" + ("STANDARD" if a.standard else "SPOT"),
        "--instance-termination-action=DELETE",  # with --max-run-duration for both models
        f"--max-run-duration={max(600, int(vm_hours * 3600) + 900)}s",  # + 15 min to upload
        "--maintenance-policy=TERMINATE",
        f"--image-family={IMAGE_FAMILY}",
        f"--image-project={IMAGE_PROJECT}",
        f"--boot-disk-size={DISK_GB[a.plan]}GB",
        f"--service-account={a.service_account}",
        "--scopes=cloud-platform",
        f"--labels=lab=training,plan={a.plan}",
        f"--metadata-from-file=startup-script={startup}",
        "--metadata=" + ",".join(f"{k}={v}" for k, v in metadata.items()),
    ]
    if a.args:  # arguments may contain commas, which --metadata would split: pass a file
        args_file = Path(f"/tmp/{run_id}.args")
        args_file.write_text(a.args)
        base[base.index(f"--metadata-from-file=startup-script={startup}")] += f",args={args_file}"
    if plan.machine in ACCELERATOR:
        base.append(f"--accelerator=count=1,type={ACCELERATOR[plan.machine]}")
    print("run id:", run_id)
    print(
        "VM deleted at the latest after",
        f"{vm_hours:.2f} h plus 15 min; training stops after {max_seconds / 3600:.2f} h",
    )
    for zone in ZONES[a.region]:
        cmd = [*base, f"--zone={zone}"]
        print("$", shlex.join(cmd))
        if a.dry_run:
            return
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"started in {zone}; results: {a.bucket}/runs/{run_id}/")
            if os.environ.get("GITHUB_STEP_SUMMARY"):
                with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
                    f.write(
                        f"Started `{run_id}` in {zone}, at most {est['usd_per_hour'] * vm_hours:.2f} USD.\n"
                    )
            return
        print(result.stderr.strip())
        capacity = (
            "ZONE_RESOURCE_POOL_EXHAUSTED",
            "STOCKOUT",
            "does not exist in zone",
            "not available",
        )
        if not any(c.lower() in result.stderr.lower() for c in capacity):
            sys.exit("not started")  # an error that another zone would not fix
    sys.exit("no zone of the region had capacity: try again later or in another region")


if __name__ == "__main__":
    main()
