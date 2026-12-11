"""Kill switch: delete every VM labeled ``lab=training`` once the budget alert reports it spent.

Deployed by ``scripts/gcp/bootstrap.sh`` as a Cloud Function on the topic ``budget-alerts``.
A budget notification carries ``costAmount`` and ``budgetAmount``; below the budget nothing
happens. Billing data arrive with a delay of hours, so this is the last of three safeguards
after the guard in the training loop and the time limit of each VM.
"""

import base64
import json
import os

import functions_framework
from google.cloud import compute_v1


@functions_framework.cloud_event
def stop_training(event) -> None:
    alert = json.loads(base64.b64decode(event.data["message"]["data"]))
    if alert["costAmount"] < alert["budgetAmount"]:
        print(f"cost {alert['costAmount']} below budget {alert['budgetAmount']}: nothing to do")
        return
    project = os.environ["PROJECT"]
    client = compute_v1.InstancesClient()
    request = compute_v1.AggregatedListInstancesRequest(
        project=project, filter="labels.lab = training"
    )
    for zone, scoped in client.aggregated_list(request=request):
        for vm in scoped.instances or []:
            print(f"budget spent: deleting {vm.name} in {zone}")
            client.delete(project=project, zone=zone.split("/")[-1], instance=vm.name)
