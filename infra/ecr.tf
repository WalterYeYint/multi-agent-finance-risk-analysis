# force_delete so `down` can remove repos that still hold images; CI rebuilds
# and pushes them after the next `up`.
resource "aws_ecr_repository" "app" {
  for_each             = toset(["backend", "worker"])
  name                 = "${var.project}-${each.key}"
  image_tag_mutability = "MUTABLE" # CI pushes :latest alongside :<sha>
  force_delete         = true

  image_scanning_configuration {
    scan_on_push = true
  }
}

# CI tags every push with the commit SHA; keep storage bounded.
resource "aws_ecr_lifecycle_policy" "app" {
  for_each   = aws_ecr_repository.app
  repository = each.value.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "Keep the 10 most recent images"
      selection = {
        tagStatus   = "any"
        countType   = "imageCountMoreThan"
        countNumber = 10
      }
      action = { type = "expire" }
    }]
  })
}
