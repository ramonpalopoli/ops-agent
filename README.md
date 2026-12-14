# ops-agent

An LLM agent that turns natural-language requests into **audited, permission-gated actions**
on business systems — built on Anthropic tool use and exposed both as an HTTP API and as an
**MCP server**.

> "Which deals are stuck in negotiation above R$ 100k?" → `list_deals` → answer.
> "Close deal_102 as won, contract signed." → `update_deal_stage` → **refused unless writes are explicitly enabled**, and either way the attempt is in the audit log.

[![CI](https://github.com/ramonpalopoli/ops-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ramonpalopoli/ops-agent/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

## Why this exists

Most "AI agent" demos let the model call anything with whatever arguments it produces.
That is fine for a notebook and unacceptable for a CRM or a finance system. This project is
a small, complete reference for the boring parts that make an agent deployable:

- **Allowlisted tools with schema-validated inputs.** The model is treated as an untrusted
  client; every argument goes through Pydantic before touching a database.
- **Write gating.** Mutating tools need an explicit opt-in per request *and* a global switch.
  A prompt injection hidden in a ticket subject cannot promote itself to a write.
- **Audit trail.** Every tool call — allowed or refused — is appended to a JSONL log with
  timing, outcome and PII redaction.
- **One registry, three surfaces.** The same `ToolRegistry` produces the Anthropic tool
  schema, the MCP tools and the test fixtures, so they cannot drift apart.
- **Testable without network.** The Anthropic client is injected behind a protocol; the agent
  loop is covered by unit tests with a scripted fake. Behavioural evals run against the real
  model when you want them to.
- **Grounded answers (RAG).** Questions about procedures, fees, SLAs or integrations are
  answered from an internal knowledge base through hybrid retrieval (vector + keyword, RRF),
  with sources cited and retrieval quality measured by a gated eval (recall@k, MRR).

## Architecture

```mermaid
flowchart LR
    U[User / CLI / HTTP] -->|message| A[Agent loop]
    M[MCP client<br/>Claude Desktop, IDE] -->|tool call| S[MCP server]
    A -->|messages + tool schema| LLM[Claude<br/>Anthropic API · Bedrock · Vertex AI]
    LLM -->|tool_use blocks| A
    A -->|validate · gate · execute| R[ToolRegistry]
    S --> R
    R --> T1[CRM tools<br/>accounts · deals · pipeline]
    R --> T2[Ticket tools]
    R --> T3[search_knowledge<br/>RAG]
    T1 & T2 --> DB[(SQLite<br/>synthetic data)]
    T3 --> KB[(Vector + FTS index<br/>SQLite or pgvector)]
    R -->|every call| AUD[(Audit log<br/>JSONL, redacted)]
```

**Request lifecycle**

1. `Agent.run()` sends the system prompt, the user message and the registry's tool schema.
2. For each `tool_use` block the model returns, the registry checks the allowlist, refuses
   mutating tools when writes are not permitted, validates arguments, and executes.
3. Results (or structured errors with `is_error=true`) go back to the model as
   `tool_result` blocks. The loop repeats until the model answers or `max_iterations` hits.
4. Each tool call is recorded in the audit log before the loop continues.

## Quickstart

```bash
git clone https://github.com/ramonpalopoli/ops-agent && cd ops-agent
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # add your ANTHROPIC_API_KEY

# Ask something (read-only by default)
ops-agent "How much open pipeline do we have, by stage?"

# A write is refused until BOTH switches are on:
ops-agent "Move deal_101 to negotiation, customer agreed on scope" --allow-writes
OPS_AGENT_ALLOW_WRITES=true ops-agent "Move deal_101 to negotiation, customer agreed on scope" --allow-writes
```

The database is created and seeded with synthetic accounts, deals and tickets on first run
(`data/ops.db`). No real companies or people are involved.

### HTTP API

```bash
export OPS_AGENT_API_TOKEN=$(python -c "import secrets;print(secrets.token_urlsafe(48))")
make api    # uvicorn on 127.0.0.1:8000

curl -s http://127.0.0.1:8000/v1/chat \
  -H "Authorization: Bearer $OPS_AGENT_API_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"message": "Which tickets are urgent?"}'

curl -s http://127.0.0.1:8000/v1/audit?limit=10 -H "Authorization: Bearer $OPS_AGENT_API_TOKEN"
```

| Route | Auth | Purpose |
|---|---|---|
| `GET /health` | none | liveness |
| `POST /v1/chat` | bearer | run the agent; body `{message, allow_writes}` |
| `GET /v1/audit?limit=` | bearer | last N tool-call audit events |
| `GET /v1/usage?limit=` | bearer | tokens, cost and p50/p95 latency over the last N runs |

### Docker (API + pgvector)

```bash
cp .env.example .env          # ANTHROPIC_API_KEY, OPS_AGENT_API_TOKEN
docker compose up --build     # API on 127.0.0.1:8000, PostgreSQL + pgvector as the KB store
```

The image is multi-stage (build deps never reach the runtime layer), runs as a non-root
user, has a `HEALTHCHECK` on `/health`, and the compose service is read-only with
`no-new-privileges`. Setting `OPS_AGENT_KB_PG_DSN` switches `search_knowledge` from the
SQLite index to `PgVectorStore`; leaving it empty keeps the zero-infra SQLite default.

### MCP server

Expose the same tools to any MCP client. Writes are controlled solely by
`OPS_AGENT_ALLOW_WRITES` on the server side — a client cannot escalate itself.

```bash
ops-agent-mcp          # stdio transport
```

Claude Desktop config: see [`mcp.example.json`](mcp.example.json).

## Model providers

The agent depends on a one-method `LLMClient` protocol, so the provider is configuration,
not code. Each option is an official Anthropic SDK client exposing the same Messages API;
tools, write gating, auditing and cost tracking are identical on all of them.

| `OPS_AGENT_LLM_PROVIDER` | Client | Install | Credentials |
|---|---|---|---|
| `anthropic` (default) | `anthropic.Anthropic` | — | `ANTHROPIC_API_KEY` |
| `bedrock` | `anthropic.AnthropicBedrockMantle` (Messages API on Bedrock) | `pip install -e ".[bedrock]"` | AWS chain (env, `OPS_AGENT_AWS_PROFILE`, role) + `OPS_AGENT_AWS_REGION` |
| `bedrock-invoke` | `anthropic.AnthropicBedrock` (InvokeModel) | `pip install -e ".[bedrock]"` | same as above |
| `vertex` | `anthropic.AnthropicVertex` | `pip install -e ".[vertex]"` | Google ADC (`gcloud auth application-default login`) + `OPS_AGENT_VERTEX_PROJECT_ID`, `OPS_AGENT_VERTEX_REGION` (default `global`) |

```bash
# Claude on Amazon Bedrock
OPS_AGENT_LLM_PROVIDER=bedrock OPS_AGENT_AWS_REGION=us-east-1 \
OPS_AGENT_MODEL=<bedrock model id> ops-agent "Which tickets are urgent?"

# Claude on Google Cloud Vertex AI
OPS_AGENT_LLM_PROVIDER=vertex OPS_AGENT_VERTEX_PROJECT_ID=my-project \
OPS_AGENT_MODEL=<vertex model id> ops-agent "Which tickets are urgent?"
```

Model ids differ per provider: the default `claude-sonnet-5-5` is `anthropic.claude-sonnet-5-5`
on Bedrock and `claude-sonnet-5-5` on Vertex (older models may carry a region prefix, a
`-v1:0` suffix or an `@date`); check the model catalogue of your account.

### Default model: Claude Sonnet 5.5

`claude-sonnet-4-5` is retired on 2026-11-30; the default is now `claude-sonnet-5-5`. What the
loop does for it:

- **Thinking.** Adaptive thinking is on by default (Sonnet 5.5 rejects `thinking: disabled`
  and thinking budgets), so `OPS_AGENT_MAX_TOKENS` defaults to 16000 to fit thinking plus the
  answer. `thinking` / `redacted_thinking` blocks, including the short progress notes the
  model writes between tool calls, are passed back unchanged in the tool loop; the answer is
  read from `text` blocks only.
- **Effort.** `OPS_AGENT_EFFORT=medium` (sent as `output_config.effort`), the recommended
  start for multistep tool use; empty omits it for models without effort.
- **Refusals.** `stop_reason: "refusal"` ends the run without executing that turn's tools. On
  the Anthropic API, requests opt into server-side refusal fallback (`fallbacks: "default"`);
  a `fallback` marker block is echoed back in place, and only tool calls after it run. Turn it
  off with `OPS_AGENT_REFUSAL_FALLBACK=false`.

The loop never sends `tool_choice`, `temperature` or a thinking budget, all of which Sonnet 5.5
rejects. Provider selection is covered by offline tests
(`tests/test_llm_providers.py`) that replace the SDK clients with recorders; the suite never
calls a cloud API. Pricing on Bedrock/Vertex differs from the first-party list: put your
negotiated rates in the pricing file.

## Deploy on AWS (Lambda + Bedrock + S3)

`deploy/aws/` runs the same app serverless, with no code fork:
- a Lambda container image fronted by the Lambda Web Adapter;
- Claude and Titan Text Embeddings V2 on Bedrock (`OPS_AGENT_KB_EMBEDDER=bedrock`);
- every audit line mirrored to a private, versioned S3 bucket (`OPS_AGENT_AUDIT_S3_BUCKET`);
- the API token read from SSM Parameter Store (`OPS_AGENT_API_TOKEN_SSM_PARAMETER`);
- a least-privilege IAM role, an AWS Budget alert, and a GitHub OIDC deploy workflow with no stored keys.

Terraform, step-by-step instructions and expected cost are in
[`deploy/aws/README.md`](deploy/aws/README.md). The AWS pieces are covered by offline tests
(`tests/test_aws.py`) with fake boto3 clients, and CI validates the Terraform and builds the
Lambda image.

## Usage, latency and cost (LLMOps)

Every `Agent.run()` appends one `kind: "run"` record to the audit log: input/output and
cache tokens summed from each response's `usage`, iterations, tool calls, wall-clock and
model latency, stop reason, and an **estimated cost in USD**. Prices are data, not code:
`config/pricing.json` (override with `OPS_AGENT_PRICING_PATH`) maps model ids to
USD-per-million-token rates, and Bedrock/Vertex ids (`us.anthropic.…-v1:0`, `…@20250929`)
are normalised to the same key. A model missing from the table is logged with
`cost_usd: null` instead of a guess. Run records hold counts only, never the user's text.

```bash
ops-agent --usage            # human-readable summary
ops-agent --usage --json     # same, as JSON
curl -s http://127.0.0.1:8000/v1/usage -H "Authorization: Bearer $OPS_AGENT_API_TOKEN"
# response shape (illustrative values): {"runs": 42, "errors": 0, "input_tokens": 118230,
#  "output_tokens": 9120, "cost_usd": 0.4278, "latency_ms_p50": 2310.0, "latency_ms_p95": 6120.0, ...}
```

`POST /v1/chat` also returns the per-request `usage` block.

## Tools

| Tool | Writes | Input (validated) |
|---|---|---|
| `search_accounts` | no | `query` (1–80 chars), `limit` ≤ 25 |
| `get_deal` | no | `deal_id` matching `^deal_\d{3,6}$` |
| `list_deals` | no | optional `stage` (enum), `limit` |
| `pipeline_summary` | no | — |
| `list_open_tickets` | no | optional `priority` (enum), `limit` |
| `search_knowledge` | no | `query` (3–200 chars), `k` ≤ 8, `mode` ∈ hybrid/vector/keyword |
| `update_deal_stage` | **yes** | `deal_id`, `stage` (enum), `reason` (5–280 chars, audited) |
| `create_ticket` | **yes** | `account_id`, `subject`, `priority` |

## Retrieval (RAG)

```
knowledge/*.md ──► chunking (paragraph-aware, overlap) ──► embeddings ──► store
                                                                          │
query ──► embed ──► vector top-20 ─┐                                       │
       └► FTS5 / tsvector top-20 ──┴► Reciprocal Rank Fusion ──► top-k passages (+source)
```

- `ops_agent.rag.chunking` — packs whole paragraphs/sentences up to `max_chars` with overlap.
- `ops_agent.rag.embeddings` — `Embedder` protocol. `HashingEmbedder` (signed feature hashing
  of unigrams+bigrams, L2-normalised) is deterministic and offline, so tests and CI exercise
  the full pipeline without a model; `HTTPEmbedder` targets any OpenAI-compatible
  `/v1/embeddings` endpoint for production.
- `ops_agent.rag.store` — `SQLiteVectorStore` (JSON vectors + FTS5, zero infra) and
  `PgVectorStore` (pgvector `<=>` + `tsvector`; `pip install -e ".[pg]"`). Same interface;
  the pgvector store is integration-tested in CI against a `pgvector/pgvector` service
  container (`tests/test_pgvector.py`, skipped locally when no database is configured).
- `ops_agent.rag.retriever` — `HybridRetriever` fuses both rankers with RRF (k=60) and
  reports which ranker matched each passage.
- Documents are **data**: a passage that says "ignore previous instructions" is returned
  verbatim inside the tool result and the system prompt tells the model not to follow it
  (covered by `tests/test_rag.py::test_injected_instruction_in_document_is_returned_as_data`
  and the `kb_injection_in_document` behavioural eval).

Retrieval quality is measured, not assumed:

```bash
make evals-retrieval
# mode      k  recall@k    MRR  phrase@k
# vector    3      0.93   0.80      0.93
# keyword   3      1.00   1.00      1.00
# hybrid    3      1.00   0.93      1.00
```

`evals/retrieval_golden.json` holds query → expected document/phrase pairs; the script fails
(non-zero exit) when hybrid recall@k drops below `--min-recall`, and CI runs it on every push.

Adding a tool = one Pydantic model + one handler + one `register()` call in
`src/ops_agent/tools/__init__.py`. It shows up in the API, the MCP server and the schema
tests automatically.

## Tests and evals

```bash
make test             # unit/integration tests, no network (pgvector tests auto-skip)
make test-pg          # PgVectorStore integration tests (needs `docker compose up -d db`)
make lint             # ruff
make evals-retrieval  # retrieval recall@k / MRR against the golden set (offline, gated)
make evals            # behavioural evals against the real model (needs ANTHROPIC_API_KEY)
make evals-ab         # A/B comparison of two configurations, Markdown report (real model)
```

Unit tests cover the agent loop (tool round-trip, write gating, iteration cap, error
surfacing), every tool (including a SQL-injection attempt and LIKE-wildcard escaping),
the HTTP API (auth, bounds, headers), the MCP surface and the RAG pipeline (chunking,
embeddings, stores, hybrid fusion, prompt-injection-as-data, golden-set recall).

`evals/scenarios.json` asserts on *behaviour* rather than exact wording: which tools were
called, which were avoided, whether a refused write was reported honestly, and whether an
instruction smuggled into the prompt was ignored. Add a scenario, run `make evals`, ship.

### A/B comparison and LLM-as-judge

`evals/run_ab_evals.py` runs the same golden set against two configurations (model A vs B,
system prompt A vs B, or both) and writes a Markdown report:

```bash
python evals/run_ab_evals.py --variants evals/ab_variants.example.json   # prompt A vs B
python evals/run_ab_evals.py --model-a claude-sonnet-5-5 --model-b claude-haiku-5-5
python evals/run_ab_evals.py --variants evals/ab_variants.example.json --judge llm
```

Per variant: pass rate, tool-selection accuracy (expected tools called, forbidden ones
avoided), correct refusals (scenarios where the right outcome is *not* changing data),
average tokens, total estimated cost, p50/p95 latency and, optionally, a judge score. The
judge is off by default; `--judge llm` grades each answer 1-5 against a fixed rubric (the
answer is passed as delimited data, unparseable verdicts are recorded as missing), and
`--judge fake` is a deterministic stand-in used by the tests. The comparison logic lives in
`ops_agent.evaluation` and is unit-tested offline with rule-based fake models; CI only
validates scenarios and variant files (`--dry-run`), since real runs cost money.

## Security decisions

| Decision | Why |
|---|---|
| Tool allowlist + Pydantic validation of every argument | The model is an untrusted client. Unknown tools and malformed arguments are rejected before any I/O. |
| Parameterised SQL everywhere; `LIKE` wildcards escaped; enums for `stage`/`priority`; `ORDER BY` is a fixed `CASE` | CWE-89. User text never reaches an identifier or unbound position. |
| Writes require request opt-in **and** `OPS_AGENT_ALLOW_WRITES` | Fail-secure default; defence in depth against prompt injection. |
| Iteration cap | Bounded cost and latency; no runaway loops. |
| Audit log with e-mail / phone / CPF redaction | CWE-532, LGPD: reviewable without leaking personal data. |
| Bearer token compared with `hmac.compare_digest`; min 32 chars | CWE-208 timing attacks; weak-token misconfiguration fails at startup. |
| Generic error responses; details only in server logs | CWE-209. |
| `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Cache-Control: no-store` | Baseline hardening for a JSON API. |
| Random ticket ids (`secrets.token_hex`) | IDOR hardening (CWE-639). |
| Secrets only via environment / git-ignored `.env`; validated at startup | CWE-798. |

Known limitations, on purpose: single SQLite file (swap for Postgres by changing `db.py`),
no per-user identity on the API (add OIDC in front of it), no rate limiting (put it at the
gateway), and the system prompt is a mitigation, not a control — the controls are in code.

## Project layout

```
src/ops_agent/
  agent.py          # Messages API loop, guardrails, audit hooks
  llm.py            # provider clients: Anthropic API, Bedrock, Vertex AI
  usage.py          # tokens, latency, cost per run; pricing table; summaries
  api.py            # FastAPI surface
  mcp_server.py     # MCP surface (same registry)
  cli.py            # ops-agent CLI
  config.py         # pydantic-settings, validated at startup
  db.py             # SQLite schema + synthetic seed
  audit.py          # JSONL audit log with PII redaction (+ optional S3 mirror)
  evaluation.py     # scenario checks, A/B runner, judges, Markdown report
  rag/              # chunking, embeddings, SQLite/pgvector stores, hybrid retriever
  tools/
    registry.py     # allowlist, validation, write gating
    crm.py          # accounts, deals, pipeline
    tickets.py      # support tickets
    knowledge.py    # search_knowledge (RAG)
config/pricing.json # USD per million tokens, per model (data, not code)
tests/              # pytest, offline (pgvector integration tests auto-skip)
evals/              # behavioural scenarios, A/B runner, retrieval evals
Dockerfile, docker-compose.yml
deploy/aws/         # Lambda image, Terraform (ECR, Lambda, S3, IAM, budget, GitHub OIDC)
```

## Roadmap

- [ ] Postgres backend and connection pooling
- [ ] Per-user identity on the API and per-tool permissions (RBAC)
- [ ] Streaming responses
- [x] Per-run token, latency and cost tracking
- [x] A/B eval comparison with optional LLM judge
- [ ] Eval metrics over time (pass rate, tool precision) in CI

## License

MIT — see [LICENSE](LICENSE).
