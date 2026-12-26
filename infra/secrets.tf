# Runtime secrets. The containers receive them as env vars via the task
# definitions' `secrets` (ECS resolves them at task start with the execution
# role). Values are written with write-only arguments: Terraform sends them to
# AWS but never records them in state.
#
# recovery_window_in_days = 0 deletes immediately on destroy, so the next `up`
# can recreate the same names (the default 30-day window would block that).

locals {
  secret_values = merge(
    {
      "database-url" = { env = "DATABASE_URL", value = var.database_url }
      "polygon-key"  = { env = "POLYGON_API_KEY", value = var.polygon_api_key }
    },
    var.enable_openai_secret ? {
      "openai-key" = { env = "OPENAI_API_KEY", value = var.openai_api_key }
    } : {}
  )
  # Non-ephemeral view (secret name → env var) for for_each keys: ephemeral
  # values can't drive for_each.
  secret_names = merge(
    { "database-url" = "DATABASE_URL", "polygon-key" = "POLYGON_API_KEY" },
    var.enable_openai_secret ? { "openai-key" = "OPENAI_API_KEY" } : {}
  )
}

resource "aws_secretsmanager_secret" "app" {
  for_each                = local.secret_names
  name                    = "${var.project}/${each.key}"
  recovery_window_in_days = 0
}

resource "aws_secretsmanager_secret_version" "app" {
  for_each                 = local.secret_names
  secret_id                = aws_secretsmanager_secret.app[each.key].id
  secret_string_wo         = local.secret_values[each.key].value
  secret_string_wo_version = var.secrets_version
}

locals {
  container_secrets = [
    for k, env in local.secret_names : {
      name      = env
      valueFrom = aws_secretsmanager_secret.app[k].arn
    }
  ]
}
