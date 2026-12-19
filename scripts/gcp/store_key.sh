#!/usr/bin/env bash
# Only for a GPU provider outside GCP: a key with which its machines reach the project's bucket.
# Run once in Cloud Shell, from the repository root, after scripts/gcp/bootstrap.sh:
#
#   bash scripts/gcp/store_key.sh PROJECT_ID
#
# It creates a service account that may read and write objects in the runs bucket and nothing
# else, and an HMAC key for it: the bucket's S3-compatible endpoint accepts that key, so a
# machine anywhere reaches the bucket with any S3 client (lab.core.store). It prints the
# repository variable and the two secrets to set; the secret is shown once, so set it right away.
# Delete the key when the provider is no longer used: gcloud storage hmac update ACCESS_ID
# --deactivate, then gcloud storage hmac delete ACCESS_ID.
set -euo pipefail
PROJECT=${1:?project id}
BUCKET=gs://${PROJECT}-runs
STORE=lab-store@${PROJECT}.iam.gserviceaccount.com

gcloud config set project "$PROJECT" >/dev/null
if ! gcloud iam service-accounts describe "$STORE" >/dev/null 2>&1; then
  gcloud iam service-accounts create lab-store --display-name "GPU machines outside GCP: runs bucket only"
fi
gcloud storage buckets add-iam-policy-binding "$BUCKET" --member "serviceAccount:$STORE" \
  --role roles/storage.objectAdmin >/dev/null
KEY=$(gcloud storage hmac create "$STORE" --format "value(metadata.accessId,secret)")
cat <<OUT

Repository variable (Settings, Secrets and variables, Actions, Variables):
  STORE_ENDPOINT = https://storage.googleapis.com
Repository secrets (same page, Secrets):
  STORE_ACCESS_KEY_ID     = $(echo "$KEY" | cut -f1)
  STORE_SECRET_ACCESS_KEY = $(echo "$KEY" | cut -f2)
OUT
