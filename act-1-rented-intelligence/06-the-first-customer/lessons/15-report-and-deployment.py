"""06.15 · The go/no-go report and the deployment.

The handover ends with two documents that are generated, never written by hand: the go/no-go
report that the customer signs, and the settings of the deployment that follow from
it. Both come from the recorded measurements of this chapter (``lab.handover.examples``):

* ``go-no-go-report.md``: per workflow the runs, the failures, the bound on the failure rate, the
  decision and who writes from now on; the suite comparison with the frontier model; the
  customer's decisions D1 to D4; the gateway's controls with what lessons 06.9 to 06.14
  measured; the monthly cost as a calculation; the conditions under which a
  workflow goes back to assist mode; the customer's next question, with the API cost of the
  installers' batches as a calculation.
* ``deploy/base/agent.env``: every workflow in shadow mode, for the pilot.
* ``deploy/handover/agent.env``: after the signature, ``live`` for the workflows with a Go and
  ``assist`` for the rest.

The Kubernetes manifests in ``deploy/`` describe the service around the agent: a queue for the
tickets, the agent on nodes in the EU, its keys in Secrets created outside the files, an object
store for the trace of every episode, and a second queue, read by the support team, for tickets
that failed five times. The agent has no rights in the cluster and reaches only the queue and HTTPS
endpoints, and every workflow starts in shadow mode. A change from assist to live is a reviewed
change of one line, with the signed report as its justification. The checkpoint checks these rules
on the files.

    uv run python act-1-rented-intelligence/06-the-first-customer/lessons/15-report-and-deployment.py
    uv run python act-1-rented-intelligence/06-the-first-customer/lessons/15-report-and-deployment.py --write

The first call prints the report and says whether the committed files are current; ``--write``
regenerates them after a new recording. The manifests are plain Kubernetes, bound to no provider.
To see what would be applied (the repository ships no container image of the agent; the
checkpoint's task 5 is to write one and apply them):

    kubectl kustomize act-1-rented-intelligence/06-the-first-customer/deploy/handover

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
