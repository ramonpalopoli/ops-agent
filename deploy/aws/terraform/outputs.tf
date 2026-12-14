output "ecr_repository_url" {
  value = aws_ecr_repository.app.repository_url
}

output "function_url" {
  value = local.deploy ? aws_lambda_function_url.app[0].function_url : null
}

output "audit_bucket" {
  value = aws_s3_bucket.audit.bucket
}

output "github_deploy_role_arn" {
  value = local.ci ? aws_iam_role.ci[0].arn : null
}
