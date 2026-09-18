"""MCP server exposing the same tool registry to any MCP client (Claude Desktop, IDEs, ...).

The registry is the single source of truth: every registered tool becomes an MCP tool with
its Pydantic schema, description and write-gating intact. Run with `ops-agent-mcp` (stdio).

Write permission for the MCP surface is controlled by OPS_AGENT_ALLOW_WRITES only — an
MCP client cannot escalate itself.
"""

from __future__ import annotations

import json
from typing import Any

try:  # mcp >= 2.0 renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP

from ops_agent.audit import AuditEvent, AuditLog
from ops_agent.config import get_settings
from ops_agent.db import init_db
from ops_agent.tools import ToolError, build_registry
from ops_agent.tools.registry import ToolSpec


def build_server() -> FastMCP:
    settings = get_settings()
    init_db(settings.db_path)
    registry = build_registry()
    audit = AuditLog(settings.audit_log_path)
    server = FastMCP("ops-agent", instructions="Operations tools: CRM, pipeline and tickets.")

    for spec in registry.specs():
        _register(server, spec, registry, audit)
    return server


def _register(server: FastMCP, spec: ToolSpec, registry: Any, audit: AuditLog) -> None:
    settings = get_settings()
    label = " [writes data]" if spec.mutates else ""

    # FastMCP derives the input schema from the function signature, so we expose a single
    # `arguments` object that is validated by the registry's Pydantic model.
    def _call(arguments: dict[str, Any] | None = None) -> str:
        args = arguments or {}
        try:
            out = registry.execute(
                spec.name, args, db_path=settings.db_path, allow_writes=settings.allow_writes
            )
            ok, err = True, None
        except ToolError as exc:
            out, ok, err = {"error": str(exc)}, False, str(exc)
        audit.record(
            AuditEvent(
                session_id="mcp",
                tool=spec.name,
                args=args,
                allowed=not (spec.mutates and not settings.allow_writes),
                ok=ok,
                mutates=spec.mutates,
                duration_ms=0,
                error=err,
            )
        )
        return json.dumps(out, ensure_ascii=False, default=str)

    _call.__name__ = spec.name
    schema_hint = json.dumps(spec.input_model.model_json_schema().get("properties", {}))
    server.tool(name=spec.name, description=f"{spec.description}{label} Arguments: {schema_hint}")(
        _call
    )


def main() -> None:
    build_server().run()


if __name__ == "__main__":
    main()
