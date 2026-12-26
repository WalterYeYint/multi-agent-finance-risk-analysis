output "site_url" {
  value = var.domain_name == "" ? "https://${aws_cloudfront_distribution.main.domain_name}" : "https://${var.domain_name}"
}

output "cloudfront_domain" {
  description = "Point the apex record at this (Cloudflare flattens the CNAME). Changes on every fresh `up`."
  value       = aws_cloudfront_distribution.main.domain_name
}

output "cloudfront_distribution_id" {
  description = "GitHub repo secret CLOUDFRONT_DISTRIBUTION_ID."
  value       = aws_cloudfront_distribution.main.id
}

output "frontend_bucket" {
  description = "GitHub repo secret FRONTEND_S3_BUCKET."
  value       = aws_s3_bucket.frontend.id
}

output "ecr_repositories" {
  value = { for k, r in aws_ecr_repository.app : k => r.repository_url }
}

output "cluster" {
  value = aws_ecs_cluster.main.name
}
