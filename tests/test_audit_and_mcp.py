from __future__ import annotations

import asyncio
import json

from ops_agent import mcp_server
from ops_agent.audit import AuditEvent, redact


def test_redact_masks_pii():
    sample = {
        "note": "call joao.silva@example.com or +55 (11) 91234-5678, CPF 123.456.789-09",
        "nested": ["ana@corp.io", {"phone": "11 98765-4321"}],
        "amount": 1200,
    }
    out = redact(sample)
    assert out["note"] == "call [email] or [phone], CPF [cpf]"
    assert out["nested"][0] == "[email]"
    assert out["nested"][1]["phone"] == "[phone]"
    assert out["amount"] == 1200


def test_audit_log_writes_redacted_jsonl(audit):
    audit.record(
        AuditEvent(
            session_id="s1",
            tool="create_ticket",
            args={"subject": "Contact maria@example.com"},
            allowed=True,
            ok=True,
            mutates=True,
            duration_ms=3,
        )
    )
    raw = audit.path.read_text(encoding="utf-8").strip()
    assert "maria@example.com" not in raw
    event = json.loads(raw)
    assert event["tool"] == "create_ticket" and event["args"]["subject"] == "Contact [email]"
    assert audit.tail(1)[0]["event_id"] == event["event_id"]


def test_mcp_server_exposes_registry_tools(settings, monkeypatch):
    monkeypatch.setattr(mcp_server, "get_settings", lambda: settings)
    server = mcp_server.build_server()
    tools = asyncio.run(server.list_tools())
    names = sorted(t.name for t in tools)
    assert names == [
        "create_ticket",
        "get_deal",
        "list_deals",
        "list_open_tickets",
        "pipeline_summary",
        "search_accounts",
        "search_knowledge",
        "update_deal_stage",
    ]
    writes = {t.name for t in tools if "[writes data]" in (t.description or "")}
    assert writes == {"create_ticket", "update_deal_stage"}


def test_mcp_tool_call_executes_against_db(settings, monkeypatch):
    monkeypatch.setattr(mcp_server, "get_settings", lambda: settings)
    server = mcp_server.build_server()
    result = asyncio.run(server.call_tool("search_accounts", {"arguments": {"query": "Bistr"}}))
    # mcp 2.x returns CallToolResult(.content); 1.x returns a list (or (list, dict) tuple).
    content = getattr(result, "content", result)
    content = content[0] if isinstance(content, tuple) else content
    text = content[0].text
    assert json.loads(text)["accounts"][0]["id"] == "acc_002"
