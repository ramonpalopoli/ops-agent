# syntax=docker/dockerfile:1
# Multi-stage build: dependencies are compiled in a throwaway stage, the runtime image only
# carries the virtualenv, the knowledge base and the pricing table. Runs as a non-root user.

FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# `pg` adds psycopg for the pgvector store; provider extras can be added with
# --build-arg EXTRAS=pg,bedrock (or vertex).
ARG EXTRAS=pg
RUN pip install ".[${EXTRAS}]"

FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    OPS_AGENT_DB_PATH=/app/data/ops.db \
    OPS_AGENT_AUDIT_LOG_PATH=/app/data/audit.jsonl \
    OPS_AGENT_KB_DIR=/app/knowledge \
    OPS_AGENT_PRICING_PATH=/app/config/pricing.json
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY knowledge ./knowledge
COPY config ./config
RUN mkdir -p /app/data && chown -R app:app /app/data
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2).status == 200 else 1)"]
CMD ["uvicorn", "ops_agent.api:app", "--host", "0.0.0.0", "--port", "8000"]
