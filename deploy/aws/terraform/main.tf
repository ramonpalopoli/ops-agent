locals {
  account_id = data.aws_caller_identity.current.account_id
  deploy     = var.image_tag != ""
}

# --- Container registry ---------------------------------------------------------------
resource "aws_ecr_repository" "app" {
  name                 = var.name
  image_tag_mutability = "IMMUTABLE" # a deployed tag can never be silently replaced
  image_scanning_configuration {
    scan_on_push = true
  }
  encryption_configuration {
    encryption_type = "AES256"
  }
}

resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name
  policy     = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the last 10 images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 10 }
      action       = { type = "expire" }
    }]
  })
}

# --- Audit bucket (private, encrypted, versioned, TLS only) ----------------------------
resource "aws_s3_bucket" "audit" {
  bucket_prefix = "${var.name}-audit-"
}

resource "aws_s3_bucket_ownership_controls" "audit" {
  bucket = aws_s3_bucket.audit.id
  rule {
    object_ownership = "BucketOwnerEnforced" # ACLs disabled
  }
}

resource "aws_s3_bucket_public_access_block" "audit" {
  bucket                  = aws_s3_bucket.audit.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "audit" {
  bucket = aws_s3_bucket.audit.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_versioning" "audit" {
  bucket = aws_s3_bucket.audit.id
  versioning_configuration {
    status = "Enabled" # overwrites and deletes stay recoverable
  }
}

resource "aws_s3_bucket_lifecycle_configuration" "audit" {
  bucket = aws_s3_bucket.audit.id
  rule {
    id     = "expire-audit"
    status = "Enabled"
    filter {
      prefix = "audit/"
    }
    expiration {
      days = var.audit_retention_days
    }
    noncurrent_version_expiration {
      noncurrent_days = 30
    }
  }
}

resource "aws_s3_bucket_policy" "audit_tls_only" {
  bucket = aws_s3_bucket.audit.id
  policy = jsonencode({
    Version   = "2012-10-17"
    Statement = [{
      Sid       = "DenyInsecureTransport"
      Effect    = "Deny"
      Principal = "*"
      Action    = "s3:*"
      Resource  = [aws_s3_bucket.audit.arn, "${aws_s3_bucket.audit.arn}/*"]
      Condition = { Bool = { "aws:SecureTransport" = "false" } }
    }]
  })
  depends_on = [aws_s3_bucket_public_access_block.audit]
}

# --- Logs ----------------------------------------------------------------------------
resource "aws_cloudwatch_log_group" "app" {
  name              = "/aws/lambda/${var.name}"
  retention_in_days = 14
}

# --- Lambda (created once an image tag exists) ----------------------------------------
resource "aws_lambda_function" "app" {
  count         = local.deploy ? 1 : 0
  function_name = var.name
  role          = aws_iam_role.lambda.arn
  package_type  = "Image"
  image_uri     = "${aws_ecr_repository.app.repository_url}:${var.image_tag}"
  architectures = ["x86_64"]
  memory_size   = 1024
  timeout       = 120 # multi-step tool use; well under the 15 min Lambda ceiling

  reserved_concurrent_executions = var.reserved_concurrency

  environment {
    variables = {
      OPS_AGENT_LLM_PROVIDER               = var.llm_provider
      OPS_AGENT_AWS_REGION                 = var.region
      OPS_AGENT_MODEL                      = var.claude_model_id
      OPS_AGENT_REFUSAL_FALLBACK           = "false" # Anthropic-API-only feature
      OPS_AGENT_KB_EMBEDDER                = "bedrock"
      OPS_AGENT_KB_EMBEDDING_DIM           = tostring(var.embedding_dim)
      OPS_AGENT_KB_BEDROCK_EMBEDDING_MODEL = var.embedding_model_id
      OPS_AGENT_AUDIT_S3_BUCKET            = aws_s3_bucket.audit.bucket
      OPS_AGENT_AUDIT_S3_PREFIX            = "audit/"
      OPS_AGENT_API_TOKEN_SSM_PARAMETER    = var.api_token_ssm_parameter
      OPS_AGENT_ALLOW_WRITES               = "false" # fail secure: demo is read-only
    }
  }

  depends_on = [aws_cloudwatch_log_group.app, aws_iam_role_policy.lambda]
}

# Public HTTPS endpoint. Auth is the app's own bearer token (timing-safe compare); every
# route except /health requires it.
resource "aws_lambda_function_url" "app" {
  count              = local.deploy ? 1 : 0
  function_name      = aws_lambda_function.app[0].function_name
  authorization_type = "NONE"
}

# --- Cost guardrail --------------------------------------------------------------------
resource "aws_budgets_budget" "monthly" {
  count        = var.budget_email == "" ? 0 : 1
  name         = "${var.name}-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = [var.budget_email]
  }
  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = [var.budget_email]
  }
}
