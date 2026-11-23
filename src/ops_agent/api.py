"""HTTP API around the agent (FastAPI).

Security posture
- Bearer token auth on every non-health route, compared with `hmac.compare_digest`
  (timing-safe, CWE-208). Missing/invalid token -> 401 with a generic message.
- Request bodies are strictly typed and size-bounded (Pydantic), so oversized or malformed
  input is rejected before reaching the agent.
- Errors return a generic message; details go to server logs only (CWE-209).
- Security headers on every response; no state change on GET.
"""

from __future__ import annotations

import hmac
import logging
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from ops_agent.agent import Agent, make_agent
from ops_agent.audit import AuditLog
from ops_agent.config import get_settings
from ops_agent.db import init_db
from ops_agent.usage import summarize

log = logging.getLogger("ops_agent.api")
_bearer = HTTPBearer(auto_error=False)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    allow_writes: bool = False


class ToolCallOut(BaseModel):
    name: str
    ok: bool
    error: str | None = None
    duration_ms: int


class UsageOut(BaseModel):
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_usd: float | None


class ChatResponse(BaseModel):
    answer: str
    tool_calls: list[ToolCallOut]
    iterations: int
    session_id: str
    usage: UsageOut | None = None


@lru_cache(maxsize=1)
def _default_agent() -> Agent:
    settings = get_settings()
    init_db(settings.db_path)
    return make_agent(settings=settings)


def get_agent() -> Agent:  # overridable in tests via app.dependency_overrides
    return _default_agent()


def require_token(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> None:
    expected = get_settings().require_api_token()
    provided = creds.credentials if creds and creds.scheme.lower() == "bearer" else ""
    if not hmac.compare_digest(provided.encode(), expected.encode()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="unauthorized")


def create_app(agent_provider: Callable[[], Agent] | None = None) -> FastAPI:
    app = FastAPI(title="ops-agent", version="0.3.0", docs_url=None, redoc_url=None)
    if agent_provider is not None:
        app.dependency_overrides[get_agent] = agent_provider

    @app.middleware("http")
    async def security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(Exception)
    async def unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.exception("unhandled error", exc_info=exc)
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/chat", response_model=ChatResponse, dependencies=[Depends(require_token)])
    def chat(body: ChatRequest, agent: Agent = Depends(get_agent)) -> ChatResponse:
        result = agent.run(body.message, allow_writes=body.allow_writes)
        return ChatResponse(
            answer=result.answer,
            tool_calls=[
                ToolCallOut(name=c.name, ok=c.ok, error=c.error, duration_ms=c.duration_ms)
                for c in result.tool_calls
            ],
            iterations=result.iterations,
            session_id=result.session_id,
            usage=UsageOut(
                model=result.usage.model,
                input_tokens=result.usage.input_tokens,
                output_tokens=result.usage.output_tokens,
                latency_ms=result.usage.latency_ms,
                cost_usd=result.usage.cost_usd,
            )
            if result.usage
            else None,
        )

    @app.get("/v1/audit", dependencies=[Depends(require_token)])
    def audit(limit: int = 50) -> dict[str, Any]:
        limit = max(1, min(limit, 200))
        return {"events": AuditLog(get_settings().audit_log_path).tail(limit)}

    @app.get("/v1/usage", dependencies=[Depends(require_token)])
    def usage(limit: int = 1000) -> dict[str, Any]:
        """Totals, cost and p50/p95 latency over the last `limit` agent runs."""
        limit = max(1, min(limit, 10000))
        runs = AuditLog(get_settings().audit_log_path).tail(limit, kind="run")
        return summarize(runs)

    return app


app = create_app()
