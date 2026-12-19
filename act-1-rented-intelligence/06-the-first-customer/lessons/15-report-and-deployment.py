"""06.15 · The go/no-go report and the deployment.

The handover ends with two documents that are generated, never written by hand: the go/no-go
report that the customer signs, and the variables of the Terraform deployment that follow from
it. Both come from the recorded measurements of this chapter (``lab.handover.examples``):

* ``go-no-go-report.md``: per workflow the runs, the failures, the bound on the failure rate, the
  decision and who writes from now on; the suite comparison with the frontier model; the
  customer's decisions D1 to D4; the gateway's controls with what lessons 06.9 to 06.14
  measured; the monthly cost as a calculation; the conditions under which a
  workflow goes back to assist mode; the customer's next question, with the API cost of the
  installers' batches as a calculation.
* ``deploy/shadow.tfvars.json``: every workflow in shadow mode, for the pilot.
* ``deploy/handover.tfvars.json``: after the signature, ``live`` for the workflows with a Go and
  ``assist`` for the rest.

The Terraform module in ``deploy/`` describes the service around the agent: a Pub/Sub topic for
the tickets, the agent on Cloud Run in an EU region, its API key in Secret Manager, a bucket for
the traces of every episode, and a dead-letter topic that the support team reads. The agent's
service account can read one secret and write traces, nothing more, and every workflow starts in
shadow mode. A change from assist to live is a reviewed change of one variable, with the signed
report as its justification. The checkpoint checks these rules on the files.

    uv run python act-1-rented-intelligence/06-the-first-customer/lessons/15-report-and-deployment.py
    uv run python act-1-rented-intelligence/06-the-first-customer/lessons/15-report-and-deployment.py --write

The first call prints the report and says whether the committed files are current; ``--write``
regenerates them after a new recording. To apply the deployment, with a GCP project of your own:

    cd act-1-rented-intelligence/06-the-first-customer/deploy
    terraform init && terraform apply -var-file=shadow.tfvars.json -var project_id=... -var image=...

Exercise: in production a person re-checks 50 live tickets per workflow every week. How many weeks
does it take to see at least one wrong ticket with 95 percent probability if the true failure
rate has risen to 0.5 percent, and how many re-checks per week would find it within two weeks?
Reference solution: ``solutions/ex15_monitoring.py``.
"""

from __future__ import annotations

import sys

from lab.core.config import get_settings
from lab.handover import examples as ex


def main() -> None:
    print(f"Mode: {get_settings().mode.value}\n")
    files = ex.deployment_files()
    print(files[ex.CHAPTER_DIR / "go-no-go-report.md"])
    for path, text in files.items():
        current = path.exists() and path.read_text(encoding="utf-8") == text
        if "--write" in sys.argv and not current:
            path.write_text(text, encoding="utf-8")
            print(f"written: {path.relative_to(ex.CHAPTER_DIR)}")
        else:
            print(f"{path.relative_to(ex.CHAPTER_DIR)}: {'current' if current else 'out of date'}")


if __name__ == "__main__":
    main()
