resource "aws_ecs_cluster" "main" {
  name = var.project
}

resource "aws_ecs_cluster_capacity_providers" "main" {
  cluster_name       = aws_ecs_cluster.main.name
  capacity_providers = ["FARGATE", "FARGATE_SPOT"]
}

resource "aws_cloudwatch_log_group" "app" {
  for_each          = toset(["backend", "worker"])
  name              = "/ecs/${var.project}/${each.key}"
  retention_in_days = var.log_retention_days
}

locals {
  base_env = {
    MODEL_PROVIDER = var.model_provider
    SEC_USER_AGENT = var.sec_user_agent
    AWS_REGION     = var.region
  }
  backend_env = merge(local.base_env, var.backend_environment)
  worker_env = merge(local.base_env, {
    WORKER_POLL_SECONDS         = "3"
    WORKER_REFRESH_SCAN_SECONDS = "300"
    WORKER_FILING_SCAN_SECONDS  = "604800"
    EDGAR_FORMS                 = "10-K,10-Q"
    EDGAR_LIMIT                 = "4"
  }, var.worker_environment)

  # Task defs reference :latest; CI pushes it and rolls the services with
  # --force-new-deployment, so a deploy never needs a new task-def revision
  # (and Terraform never sees drift from CI).
  image = { for k, r in aws_ecr_repository.app : k => "${r.repository_url}:latest" }
}

# ---- Backend: Flask API behind the ALB ---------------------------------------

resource "aws_ecs_task_definition" "backend" {
  family                   = "${var.project}-backend"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.backend_cpu
  memory                   = var.backend_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  container_definitions = jsonencode([{
    name         = "backend"
    image        = local.image["backend"]
    essential    = true
    portMappings = [{ containerPort = 8000, protocol = "tcp" }]
    environment  = [for k, v in local.backend_env : { name = k, value = v }]
    secrets      = local.container_secrets
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.app["backend"].name
        awslogs-region        = var.region
        awslogs-stream-prefix = "backend"
      }
    }
  }])
}

resource "aws_ecs_service" "backend" {
  name                              = "${var.project}-backend"
  cluster                           = aws_ecs_cluster.main.id
  task_definition                   = aws_ecs_task_definition.backend.arn
  desired_count                     = var.backend_desired_count
  launch_type                       = "FARGATE"
  health_check_grace_period_seconds = 60

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.backend.id]
    assign_public_ip = true # no NAT: public IP is the route to ECR/Bedrock/Supabase
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.backend.arn
    container_name   = "backend"
    container_port   = 8000
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  depends_on = [aws_lb_listener_rule.from_cloudfront]
}

# ---- Worker: serial queue consumer, no inbound traffic -----------------------

resource "aws_ecs_task_definition" "worker" {
  family                   = "${var.project}-worker"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.worker_cpu
  memory                   = var.worker_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.task.arn

  container_definitions = jsonencode([{
    name        = "worker"
    image       = local.image["worker"]
    essential   = true
    environment = [for k, v in local.worker_env : { name = k, value = v }]
    secrets     = local.container_secrets
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.app["worker"].name
        awslogs-region        = var.region
        awslogs-stream-prefix = "worker"
      }
    }
  }])
}

resource "aws_ecs_service" "worker" {
  name            = "${var.project}-worker"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.worker.arn
  desired_count   = var.worker_desired_count
  launch_type     = var.worker_use_spot ? null : "FARGATE"

  dynamic "capacity_provider_strategy" {
    for_each = var.worker_use_spot ? [1] : []
    content {
      capacity_provider = "FARGATE_SPOT"
      weight            = 1
    }
  }

  # Stop-then-start deploys. The default (100%/200%) briefly runs the new task
  # alongside the old one, and the new worker's startup reaper would requeue
  # the job the old worker is still running — a duplicate paid run.
  deployment_minimum_healthy_percent = 0
  deployment_maximum_percent         = 100

  network_configuration {
    subnets          = data.aws_subnets.default.ids
    security_groups  = [aws_security_group.worker.id]
    assign_public_ip = true
  }

  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  depends_on = [aws_ecs_cluster_capacity_providers.main]
}
