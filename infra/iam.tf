# Two roles, the standard ECS split:
#   execution role — used by ECS itself to pull the image, write logs, and
#                    resolve secrets at task start;
#   task role      — assumed by the application code at runtime (Bedrock).
#
# The CI deploy role (GitHub OIDC) is NOT here: it is account-level bootstrap
# that must outlive `down`, created once by deploy/iam/setup-github-oidc.sh.

data "aws_iam_policy_document" "ecs_tasks_trust" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ecs-tasks.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "execution" {
  name               = "${var.project}-task-exec"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_trust.json
}

resource "aws_iam_role_policy_attachment" "execution_managed" {
  role       = aws_iam_role.execution.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy"
}

data "aws_iam_policy_document" "read_app_secrets" {
  statement {
    actions   = ["secretsmanager:GetSecretValue"]
    resources = [for s in aws_secretsmanager_secret.app : s.arn]
  }
}

resource "aws_iam_role_policy" "execution_secrets" {
  name   = "ReadAppSecrets"
  role   = aws_iam_role.execution.id
  policy = data.aws_iam_policy_document.read_app_secrets.json
}

resource "aws_iam_role" "task" {
  name               = "${var.project}-task"
  assume_role_policy = data.aws_iam_policy_document.ecs_tasks_trust.json
}

# Same least-privilege policy the hand-built stack uses — one source of truth.
resource "aws_iam_role_policy" "task_bedrock" {
  name   = "BedrockInvoke"
  role   = aws_iam_role.task.id
  policy = file("${path.module}/../deploy/iam/bedrock-task-role-policy.json")
}
