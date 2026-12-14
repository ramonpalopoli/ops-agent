# Least privilege: the function can invoke two Bedrock models, write audit objects under
# one prefix, read one SSM parameter and write its own log group. Nothing else.

data "aws_iam_policy_document" "lambda_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["lambda.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "lambda" {
  name               = "${var.name}-lambda"
  assume_role_policy = data.aws_iam_policy_document.lambda_assume.json
}

data "aws_iam_policy_document" "lambda" {
  statement {
    sid       = "Logs"
    actions   = ["logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["${aws_cloudwatch_log_group.app.arn}:*"]
  }

  statement {
    sid     = "InvokeModels"
    actions = ["bedrock:InvokeModel"]
    # Foundation models are regional resources without an account id; cross-region
    # inference profiles (us.anthropic.*) route to the model in any of their regions.
    resources = [
      "arn:aws:bedrock:*::foundation-model/${var.embedding_model_id}",
      "arn:aws:bedrock:*::foundation-model/*anthropic*",
      "arn:aws:bedrock:${var.region}:${local.account_id}:inference-profile/${var.claude_model_id}",
    ]
  }

  statement {
    sid       = "WriteAudit"
    actions   = ["s3:PutObject"]
    resources = ["${aws_s3_bucket.audit.arn}/audit/*"]
  }

  statement {
    sid       = "ReadApiToken"
    actions   = ["ssm:GetParameter"]
    resources = ["arn:aws:ssm:${var.region}:${local.account_id}:parameter${var.api_token_ssm_parameter}"]
  }
}

resource "aws_iam_role_policy" "lambda" {
  name   = "${var.name}-lambda"
  role   = aws_iam_role.lambda.id
  policy = data.aws_iam_policy_document.lambda.json
}
