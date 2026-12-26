variable "project" {
  description = "Name prefix for every resource. Keep 'finance-agents' — the CI workflows address the cluster, services, and ECR repos by these names."
  type        = string
  default     = "finance-agents"
}

variable "region" {
  type    = string
  default = "us-east-2"
}

# ---- Custom domain (optional) ------------------------------------------------

variable "domain_name" {
  description = "Apex/alias served by CloudFront (e.g. nimbusquant.tech). Empty = use the *.cloudfront.net hostname only."
  type        = string
  default     = ""
}

# The certificate is NOT managed here: it is free, survives teardowns, and
# re-validating it in Cloudflare on every `up` would be a manual step. It is
# looked up by domain in us-east-1 (see frontend.tf).

# ---- App config (non-secret) -------------------------------------------------

variable "sec_user_agent" {
  description = "Contact string SEC EDGAR requires (\"Name email@domain\"). Without a real one SEC throttles filings ingest."
  type        = string

  validation {
    condition     = length(trimspace(var.sec_user_agent)) > 0 && !strcontains(var.sec_user_agent, "example.com")
    error_message = "Set sec_user_agent to a real contact string, not the example.com placeholder."
  }
}

variable "model_provider" {
  type    = string
  default = "bedrock"
}

variable "backend_environment" {
  description = "Extra plain env vars for the backend (e.g. REFRESH_MIN_AGE_HOURS). Merged over the defaults."
  type        = map(string)
  default     = {}
}

variable "worker_environment" {
  description = "Extra plain env vars for the worker (e.g. DAILY_COST_BUDGET_USD, RUN_TOKEN_BUDGET). Merged over the defaults."
  type        = map(string)
  default     = {}
}

# ---- Secrets -----------------------------------------------------------------
# Ephemeral: supplied per run via TF_VAR_* (infra/secrets.env, gitignored) and
# written to Secrets Manager through write-only arguments, so the values are
# never persisted in terraform.tfstate. Only needed when creating the stack or
# rotating (bump secrets_version); null is fine for plan/destroy.

variable "database_url" {
  description = "Postgres+pgvector URL (Supabase)."
  type        = string
  sensitive   = true
  ephemeral   = true
  default     = null
}

variable "polygon_api_key" {
  type      = string
  sensitive = true
  ephemeral = true
  default   = null
}

variable "openai_api_key" {
  description = "Only used when enable_openai_secret = true."
  type        = string
  sensitive   = true
  ephemeral   = true
  default     = null
}

variable "enable_openai_secret" {
  description = "Create + inject OPENAI_API_KEY. Not needed with model_provider = bedrock."
  type        = bool
  default     = false
}

variable "secrets_version" {
  description = "Bump to push new secret values (write-only args are only re-sent when this changes)."
  type        = number
  default     = 1
}

# ---- Sizing ------------------------------------------------------------------

# Backend defaults match the live Express service (0.25 vCPU / 0.5 GB): it only
# reads and enqueues, so it idles cheaply.
variable "backend_cpu" {
  type    = number
  default = 256
}

variable "backend_memory" {
  type    = number
  default = 512
}

variable "worker_cpu" {
  type    = number
  default = 256
}

variable "worker_memory" {
  description = "2048: the EDGAR ingest + embedding step OOM-killed the worker at 1024."
  type        = number
  default     = 2048
}

variable "backend_desired_count" {
  type    = number
  default = 1
}

variable "worker_desired_count" {
  description = "0 or 1 only — the worker is serial and its startup reaper assumes it is the sole worker."
  type        = number
  default     = 1

  validation {
    condition     = contains([0, 1], var.worker_desired_count)
    error_message = "worker_desired_count must be 0 or 1 (single-worker design; see src/worker.py)."
  }
}

variable "worker_use_spot" {
  description = "Run the worker on Fargate Spot (~70% cheaper). An interrupted job is requeued by the startup reaper."
  type        = bool
  default     = false
}

variable "log_retention_days" {
  type    = number
  default = 14
}
