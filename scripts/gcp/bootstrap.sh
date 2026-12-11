#!/usr/bin/env bash
# One-time setup of a GCP project for the GPU runs of chapter 09 and later. Run it in Cloud
# Shell (or anywhere gcloud is logged in as the project's owner) from the repository root:
#
#   bash scripts/gcp/bootstrap.sh PROJECT_ID BILLING_ACCOUNT_ID [REGION] [BUDGET]
#
# BUDGET is an amount with the billing account's currency, e.g. 250USD or 230EUR. If the
# project already has a budget, it is kept and only connected to the kill switch.
#
# It enables the APIs, creates a bucket for runs and checkpoints, a service account for the
# training VMs and one for GitHub Actions (reached through Workload Identity Federation, no key
# file), a budget with alerts at 50, 90 and 100 percent, and a kill switch: a function that
# deletes every training VM when the budget alert reports the budget spent. Budget data reach
# GCP with a delay of hours, so the kill switch is the last line; every run also carries a hard
# time limit on its VM and a guard in the training loop.
#
# Running it twice is safe: what exists is left as it is. At the end it prints the repository
# variables that the workflow "Train on GCP" needs.
set -euo pipefail

PROJECT=${1:?project id}
BILLING=${2:?billing account id, e.g. 0X0X0X-0X0X0X-0X0X0X}
REGION=${3:-europe-west4}
BUDGET=${4:-250USD}
REPO=${GITHUB_REPOSITORY:-$(git remote get-url origin | sed -E 's#.*github.com[:/]([^/]+/[^/.]+)(\.git)?#\1#')}
BUCKET=gs://${PROJECT}-runs
TRAINER=lab-trainer@${PROJECT}.iam.gserviceaccount.com
LAUNCHER=lab-launcher@${PROJECT}.iam.gserviceaccount.com
KILLER=lab-killswitch@${PROJECT}.iam.gserviceaccount.com

say() { printf '\n== %s\n' "$*"; }
exists() { "$@" >/dev/null 2>&1; }

say "project $PROJECT, region $REGION, budget $BUDGET, repository $REPO"
gcloud config set project "$PROJECT" >/dev/null
gcloud billing projects link "$PROJECT" --billing-account "$BILLING" >/dev/null

say "APIs"
gcloud services enable compute.googleapis.com storage.googleapis.com iam.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com cloudresourcemanager.googleapis.com \
  pubsub.googleapis.com cloudfunctions.googleapis.com run.googleapis.com \
  cloudbuild.googleapis.com eventarc.googleapis.com artifactregistry.googleapis.com \
  billingbudgets.googleapis.com logging.googleapis.com cloudquotas.googleapis.com

say "bucket $BUCKET (checkpoints older than 30 days are deleted)"
exists gcloud storage buckets describe "$BUCKET" || \
  gcloud storage buckets create "$BUCKET" --location "$REGION" --uniform-bucket-level-access
cat > /tmp/lab-lifecycle.json <<'JSON'
{"rule": [{"action": {"type": "Delete"}, "condition": {"age": 30, "matchesPrefix": ["checkpoints/"]}}]}
JSON
gcloud storage buckets update "$BUCKET" --lifecycle-file /tmp/lab-lifecycle.json >/dev/null

say "service accounts"
for sa in lab-trainer lab-launcher lab-killswitch; do
  exists gcloud iam service-accounts describe "$sa@${PROJECT}.iam.gserviceaccount.com" || \
    gcloud iam service-accounts create "$sa" --display-name "mini-frontier-lab $sa"
done
bind() { gcloud projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$1" --role "$2" --condition None >/dev/null; }
for sa in "$TRAINER" "$LAUNCHER"; do
  gcloud storage buckets add-iam-policy-binding "$BUCKET" --member "serviceAccount:$sa" \
    --role roles/storage.objectAdmin >/dev/null
done
bind "$TRAINER" roles/logging.logWriter
bind "$TRAINER" roles/compute.instanceAdmin.v1   # a VM deletes itself when its run ends
bind "$LAUNCHER" roles/compute.instanceAdmin.v1  # GitHub Actions creates and deletes VMs
bind "$KILLER" roles/compute.instanceAdmin.v1    # the kill switch deletes them all
# the kill switch's trigger runs as its service account: it must use the project, receive
# events and invoke the function
bind "$KILLER" roles/serviceusage.serviceUsageConsumer
bind "$KILLER" roles/eventarc.eventReceiver
bind "$KILLER" roles/run.invoker
gcloud iam service-accounts add-iam-policy-binding "$TRAINER" --member "serviceAccount:$LAUNCHER" \
  --role roles/iam.serviceAccountUser >/dev/null

say "Workload Identity Federation for $REPO"
exists gcloud iam workload-identity-pools describe github --location global || \
  gcloud iam workload-identity-pools create github --location global --display-name "GitHub Actions"
exists gcloud iam workload-identity-pools providers describe repo --location global --workload-identity-pool github || \
  gcloud iam workload-identity-pools providers create-oidc repo --location global \
    --workload-identity-pool github --issuer-uri https://token.actions.githubusercontent.com \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository" \
    --attribute-condition "assertion.repository == '$REPO'"
POOL=$(gcloud iam workload-identity-pools describe github --location global --format 'value(name)')
gcloud iam service-accounts add-iam-policy-binding "$LAUNCHER" --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/$POOL/attribute.repository/$REPO" >/dev/null
PROVIDER=$(gcloud iam workload-identity-pools providers describe repo --location global \
  --workload-identity-pool github --format 'value(name)')

say "budget: alerts at 50, 90 and 100 percent, published to the kill switch"
exists gcloud pubsub topics describe budget-alerts || gcloud pubsub topics create budget-alerts
NUMBER=$(gcloud projects describe "$PROJECT" --format 'value(projectNumber)')
EXISTING=$(gcloud billing budgets list --billing-account "$BILLING" --format json | python3 -c "
import json, sys
for b in json.load(sys.stdin):
    projects = b.get('budgetFilter', {}).get('projects', [])
    if 'projects/$NUMBER' in projects or 'projects/$PROJECT' in projects:
        print(b['name']); break")
if [ -n "$EXISTING" ]; then
  echo "keeping the existing budget $EXISTING, connecting it to the kill switch"
  gcloud billing budgets update "$EXISTING" \
    --notifications-rule-pubsub-topic "projects/$PROJECT/topics/budget-alerts"
else
  gcloud billing budgets create --billing-account "$BILLING" --display-name "lab $PROJECT" \
    --budget-amount "$BUDGET" --filter-projects "projects/$PROJECT" \
    --threshold-rule percent=0.5 --threshold-rule percent=0.9 --threshold-rule percent=1.0 \
    --notifications-rule-pubsub-topic "projects/$PROJECT/topics/budget-alerts"
fi

say "kill switch: delete every training VM when the budget is spent"
# freshly granted roles and enabled APIs take a few minutes to reach every service: retry
for attempt in 1 2 3 4 5; do
  if gcloud functions deploy lab-killswitch --gen2 --runtime python312 --region "$REGION" \
    --source scripts/gcp/killswitch --entry-point stop_training --trigger-topic budget-alerts \
    --service-account "$KILLER" --set-env-vars "PROJECT=$PROJECT" --quiet >/dev/null; then
    break
  fi
  [ "$attempt" = 5 ] && { echo "the kill switch could not be deployed; run this script again later"; exit 1; }
  echo "retrying in 60 s ($attempt of 5)"; sleep 60
done

say "done. Set these repository variables (Settings, Secrets and variables, Actions, Variables):"
cat <<OUT
  GCP_PROJECT      $PROJECT
  GCP_REGION       $REGION
  GCP_BUCKET       $BUCKET
  GCP_WIF_PROVIDER $PROVIDER
  GCP_LAUNCHER_SA  $LAUNCHER
  GCP_TRAINER_SA   $TRAINER
None of them is a secret: they name things, they do not grant access.
OUT
