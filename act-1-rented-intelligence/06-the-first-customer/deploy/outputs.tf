output "agent_url" {
  description = "Internal URL of the agent service."
  value       = google_cloud_run_v2_service.agent.uri
}

output "ticket_topic" {
  description = "Where the ticket system publishes new tickets."
  value       = google_pubsub_topic.tickets.id
}

output "workflow_modes" {
  description = "Who writes per workflow in this deployment."
  value       = var.workflow_modes
}
