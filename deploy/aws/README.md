# Deploying ops-agent on AWS (Lambda + Bedrock + S3)

A serverless deployment of the same FastAPI app, with no code fork:

```mermaid
flowchart LR
  C[Client] -->|HTTPS + bearer token| U[Lambda Function URL]
  U --> L[Lambda container<br/>FastAPI via Lambda Web Adapter]
  L -->|InvokeModel| B1[Bedrock: Claude]
  L -->|InvokeModel| B2[Bedrock: Titan Text Embeddings V2]
  L -->|PutObject, one object per event| S3[(S3 audit bucket<br/>private, versioned, SSE, TLS-only)]
  L -->|GetParameter| P[SSM SecureString<br/>API token]
  L --> CW[CloudWatch Logs, 14 days]
  GH[GitHub Actions] -->|OIDC, no stored keys| ECR[(ECR, immutable tags, scan on push)]
  ECR --> L
```

| Concern | Choice | Why |
|---|---|---|
| Compute | Lambda container image + [AWS Lambda Web Adapter](https://github.com/awslabs/aws-lambda-web-adapter) | Same image layout and app as `docker-compose`; pay per request, zero idle cost |
| Model | Claude on Bedrock (`OPS_AGENT_LLM_PROVIDER=bedrock-invoke`) | Uses the agent's existing provider switch; the IAM policy covers `bedrock:InvokeModel` |
| Retrieval | `BedrockEmbedder` (Titan Text Embeddings V2, 512 dims) | Real embeddings on AWS. The offline `HashingEmbedder` remains the default for tests and CI |
| Audit | Local JSONL in `/tmp` plus one S3 object per line | `/tmp` dies with the container, so S3 is the durable record. A failed S3 write fails the request (fail secure) |
| Secrets | API token in SSM Parameter Store (SecureString), read once at cold start | Keeps the secret out of Lambda env vars and Terraform state |
| Access | Least-privilege role: 2 models, 1 S3 prefix, 1 SSM parameter, 1 log group | Limits the blast radius if the function were abused |
| Writes | `OPS_AGENT_ALLOW_WRITES=false` | The cloud demo is read-only by default |
| CI/CD | GitHub OIDC role limited to `main`; manual `workflow_dispatch` | No long-lived AWS keys in GitHub; a deploy is always a deliberate action |
| Cost | AWS Budget alert (default USD 5/month); optional reserved concurrency | A runaway loop or leaked token cannot run up a large bill unnoticed |

## Steps

Prerequisites:
- An AWS account.
- Terraform 1.6 or newer.
- Docker.
- AWS CLI v2 logged in with an admin profile, for the first apply only.
- In the Bedrock console, model access enabled for Claude and Titan Text Embeddings V2 in your region.

1. **Create the API token in SSM.** The value never touches Terraform:
   ```bash
   aws ssm put-parameter --name /ops-agent/api-token --type SecureString \
     --value "$(python -c 'import secrets;print(secrets.token_urlsafe(48))')"
   ```
2. **Create the registry, bucket, roles and budget.** No function yet, because there is no image:
   ```bash
   cd deploy/aws/terraform
   cp terraform.tfvars.example terraform.tfvars   # set claude_model_id, budget_email, github_repository
   terraform init && terraform apply
   ```
3. **Push the first image and create the function:**
   ```bash
   REPO=$(terraform output -raw ecr_repository_url); TAG=$(git rev-parse --short HEAD)
   aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%/*}"
   docker build -f ../Dockerfile.lambda -t "$REPO:$TAG" ../../.. && docker push "$REPO:$TAG"
   terraform apply -var image_tag="$TAG"
   ```
4. **Smoke test:**
   ```bash
   URL=$(terraform output -raw function_url)
   curl "${URL}health"
   curl -X POST "${URL}v1/chat" -H "Authorization: Bearer <token>" \
     -H 'Content-Type: application/json' -d '{"message":"What is our refund policy?"}'
   ```
5. **Later deploys go through GitHub Actions.**
   - In the repository, create the GitHub environment `aws`.
   - Add these variables: `AWS_REGION`, `AWS_DEPLOY_ROLE_ARN` (from `terraform output github_deploy_role_arn`), `ECR_REPOSITORY=ops-agent` and `LAMBDA_FUNCTION=ops-agent`.
   - Run **Deploy to AWS Lambda** from the Actions tab.

To tear everything down, run `terraform destroy`. Empty the audit bucket first, because versioned buckets must be empty before they can be deleted.

## Expected cost (light demo traffic)

| Item | Order of magnitude |
|---|---|
| Lambda | Inside the always-free tier (1M requests and 400k GB-s per month) for a demo |
| ECR | About USD 0.10 per GB-month; the lifecycle policy keeps 10 images |
| S3 + SSM + CloudWatch | Cents per month at demo volume (standard parameters are free) |
| Titan Text Embeddings V2 | Fractions of a cent to embed the bundled knowledge base |
| Claude on Bedrock | The main cost driver, priced per input and output token. Check the Bedrock pricing page for your model and region, and put the rates in `config/pricing.json` so `/v1/usage` reports real spend |

Always check current prices for your region; the budget alert is the backstop.

## Notes and limits

- **The `bedrock` provider (Messages API endpoint).** It needs IAM permissions that differ from `bedrock:InvokeModel`. The provided policy only covers `bedrock-invoke`. Extend it before switching providers.
- **`/v1/audit` and `/v1/usage`.** They read the local trail of the instance that serves the request. The S3 bucket holds every event across instances, partitioned as `audit/YYYY/MM/DD/`, ready for Athena.
- **Knowledge base.** It is embedded at cold start into `/tmp/kb-bedrock.sqlite`. For a large corpus, set `OPS_AGENT_KB_PG_DSN` to an RDS PostgreSQL instance with pgvector instead.
- **Static checks.** CI runs `terraform fmt`, `terraform validate` and a build of the Lambda image. It never runs `terraform apply`.
