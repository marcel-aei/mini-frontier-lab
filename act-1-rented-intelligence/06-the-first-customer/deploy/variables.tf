variable "project_id" {
  description = "The GCP project of the customer's deployment."
  type        = string
}

variable "region" {
  description = "Where the agent runs and its data stays: an EU region."
  type        = string
  default     = "europe-west3"

  validation {
    condition     = startswith(var.region, "europe-")
    error_message = "The customer's data stays in the EU: choose a europe-* region."
  }
}

variable "image" {
  description = "The agent's container image."
  type        = string
}

variable "provider_name" {
  description = "The model provider: anthropic, openai or gemini."
  type        = string
}

variable "model" {
  description = "The model the go/no-go report was signed for. Another model needs a new test."
  type        = string
}

variable "workflow_modes" {
  description = "Who writes per workflow: shadow (nobody, proposals only), assist (a person approves each proposal), live (the agent alone, only after a signed Go)."
  type        = map(string)
  default = {
    rma        = "shadow"
    visit      = "shadow"
    escalation = "shadow"
  }

  validation {
    condition     = alltrue([for m in values(var.workflow_modes) : contains(["shadow", "assist", "live"], m)])
    error_message = "Every workflow mode is shadow, assist or live."
  }
}

variable "trace_retention_days" {
  description = "How long the traces of every episode are kept for the flywheel and audits."
  type        = number
  default     = 180
}
