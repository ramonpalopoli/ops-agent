variable "region" {
  description = "AWS region with Bedrock access to the chosen models (e.g. us-east-1)."
  type        = string
  default     = "us-east-1"
}

variable "name" {
  description = "Prefix for every resource name."
  type        = string
  default     = "ops-agent"
}

variable "image_tag" {
  description = "Tag of the image in the ECR repository (the deploy workflow uses the git SHA). Empty on the first apply, before any image exists."
  type        = string
  default     = ""
}

variable "llm_provider" {
  description = "bedrock-invoke (InvokeModel, covered by the IAM policy below) or bedrock (Messages API endpoint)."
  type        = string
  default     = "bedrock-invoke"
  validation {
    condition     = contains(["bedrock", "bedrock-invoke"], var.llm_provider)
    error_message = "llm_provider must be bedrock or bedrock-invoke."
  }
}

variable "claude_model_id" {
  description = "Bedrock model or inference-profile id for Claude, exactly as the Bedrock console shows it (e.g. us.anthropic.<model>)."
  type        = string
}

variable "embedding_model_id" {
  type    = string
  default = "amazon.titan-embed-text-v2:0"
}

variable "embedding_dim" {
  type    = number
  default = 512
  validation {
    condition     = contains([256, 512, 1024], var.embedding_dim)
    error_message = "Titan Text Embeddings V2 supports 256, 512 or 1024."
  }
}

variable "api_token_ssm_parameter" {
  description = "Name of an SSM SecureString holding the API bearer token. Create it yourself (see README) so the secret never lands in Terraform state."
  type        = string
  default     = "/ops-agent/api-token"
}

variable "reserved_concurrency" {
  description = "Hard cap on parallel executions (cost and abuse ceiling). null = account pool; new accounts often cannot reserve concurrency."
  type        = number
  default     = null
}

variable "budget_usd" {
  description = "Monthly AWS budget; alerts at 80% actual and 100% forecast."
  type        = number
  default     = 5
}

variable "budget_email" {
  description = "Where budget alerts go. Empty = no budget resource."
  type        = string
  default     = ""
}

variable "audit_retention_days" {
  type    = number
  default = 365
}

variable "github_repository" {
  description = "owner/repo allowed to deploy through GitHub OIDC. Empty = no CI role."
  type        = string
  default     = ""
}
