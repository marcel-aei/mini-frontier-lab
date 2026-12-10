# The agent's deployment for the customer: a ticket queue, the agent as a service, its traces.
#
# Tickets arrive on a Pub/Sub topic from the customer's ticket system. A push subscription
# delivers each ticket to the agent, a Cloud Run service in an EU region, which handles it in the
# mode of its workflow (variable workflow_modes) and stores the trace of the episode. A ticket the
# agent cannot take after five attempts lands on a dead-letter topic that the support team reads.
#
# Two rules are built into the resources, not left to the code: the agent's service account can
# read exactly one secret and write traces, nothing else; and every workflow starts in shadow
# mode, so a live workflow needs an explicit, reviewed change of workflow_modes (see
# handover.tfvars.json, generated from the signed go/no-go report).

terraform {
  required_version = ">= 1.6"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_service_account" "agent" {
  account_id   = "support-agent"
  display_name = "Support agent (chapter 06)"
}

resource "google_service_account" "pusher" {
  account_id   = "ticket-pusher"
  display_name = "Pub/Sub push to the support agent"
}

# The model provider's API key. Its value is added out of band, never in Terraform state.
resource "google_secret_manager_secret" "model_api_key" {
  secret_id = "support-agent-model-api-key"
  replication {
    user_managed {
      replicas {
        location = var.region
      }
    }
  }
}

resource "google_secret_manager_secret_iam_member" "agent_reads_key" {
  secret_id = google_secret_manager_secret.model_api_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.agent.email}"
}

# Traces of every episode: the material of the pilot review, the flywheel and the audits.
resource "google_storage_bucket" "traces" {
  name                        = "${var.project_id}-support-agent-traces"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"

  lifecycle_rule {
    condition {
      age = var.trace_retention_days
    }
    action {
      type = "Delete"
    }
  }
}

resource "google_storage_bucket_iam_member" "agent_writes_traces" {
  bucket = google_storage_bucket.traces.name
  role   = "roles/storage.objectCreator"
  member = "serviceAccount:${google_service_account.agent.email}"
}

resource "google_cloud_run_v2_service" "agent" {
  name     = "support-agent"
  location = var.region
  ingress  = "INGRESS_TRAFFIC_INTERNAL_ONLY"

  template {
    service_account                  = google_service_account.agent.email
    max_instance_request_concurrency = 4
    timeout                          = "300s"

    scaling {
      min_instance_count = 0
      max_instance_count = 10
    }

    containers {
      image = var.image

      env {
        name  = "MODEL_PROVIDER"
        value = var.provider_name
      }
      env {
        name  = "MODEL"
        value = var.model
      }
      env {
        name  = "WORKFLOW_MODES"
        value = jsonencode(var.workflow_modes)
      }
      env {
        name  = "TRACE_BUCKET"
        value = google_storage_bucket.traces.name
      }
      env {
        name = "MODEL_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.model_api_key.secret_id
            version = "latest"
          }
        }
      }
    }
  }

  depends_on = [google_secret_manager_secret_iam_member.agent_reads_key]
}

resource "google_cloud_run_v2_service_iam_member" "pusher_invokes_agent" {
  name     = google_cloud_run_v2_service.agent.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.pusher.email}"
}

resource "google_pubsub_topic" "tickets" {
  name = "support-tickets"
  message_storage_policy {
    allowed_persistence_regions = [var.region]
  }
}

resource "google_pubsub_topic" "dead_letter" {
  name = "support-tickets-for-people"
  message_storage_policy {
    allowed_persistence_regions = [var.region]
  }
}

resource "google_pubsub_subscription" "agent" {
  name                 = "support-agent"
  topic                = google_pubsub_topic.tickets.id
  ack_deadline_seconds = 300

  push_config {
    push_endpoint = google_cloud_run_v2_service.agent.uri
    oidc_token {
      service_account_email = google_service_account.pusher.email
    }
  }

  dead_letter_policy {
    dead_letter_topic     = google_pubsub_topic.dead_letter.id
    max_delivery_attempts = 5
  }

  retry_policy {
    minimum_backoff = "10s"
    maximum_backoff = "600s"
  }
}

# Pub/Sub moves undeliverable tickets to the dead-letter topic with its own service agent.
data "google_project" "this" {}

locals {
  pubsub_agent = "serviceAccount:service-${data.google_project.this.number}@gcp-sa-pubsub.iam.gserviceaccount.com"
}

resource "google_pubsub_topic_iam_member" "dead_letter_publisher" {
  topic  = google_pubsub_topic.dead_letter.id
  role   = "roles/pubsub.publisher"
  member = local.pubsub_agent
}

resource "google_pubsub_subscription_iam_member" "dead_letter_subscriber" {
  subscription = google_pubsub_subscription.agent.id
  role         = "roles/pubsub.subscriber"
  member       = local.pubsub_agent
}
