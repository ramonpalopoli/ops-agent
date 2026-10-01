from __future__ import annotations

import pytest

from ops_agent.tools import ToolError, WriteNotPermitted


def test_registry_exposes_expected_tools(registry):
    assert registry.names() == [
        "create_ticket",
        "get_deal",
        "list_deals",
        "list_open_tickets",
        "pipeline_summary",
        "search_accounts",
        "search_knowledge",
        "update_deal_stage",
    ]
    schemas = registry.anthropic_tools()
    assert all({"name", "description", "input_schema"} <= set(s) for s in schemas)
    assert all("title" not in s["input_schema"] for s in schemas)


def test_search_accounts_matches_partial_name(registry, db_path):
    out = registry.execute(
        "search_accounts", {"query": "aurora"}, db_path=db_path, allow_writes=False
    )
    assert out["count"] == 1
    assert out["accounts"][0]["id"] == "acc_001"


def test_search_treats_like_wildcards_literally(registry, db_path):
    # '%' would match everything if it were not escaped.
    out = registry.execute("search_accounts", {"query": "%"}, db_path=db_path, allow_writes=False)
    assert out["count"] == 0


def test_sql_injection_attempt_is_harmless(registry, db_path):
    payload = "' OR 1=1; DROP TABLE accounts; --"
    out = registry.execute(
        "search_accounts", {"query": payload[:80]}, db_path=db_path, allow_writes=False
    )
    assert out["count"] == 0
    # Table still exists and is intact.
    again = registry.execute(
        "search_accounts", {"query": "Arena"}, db_path=db_path, allow_writes=False
    )
    assert again["count"] == 1


def test_unknown_tool_is_rejected(registry, db_path):
    with pytest.raises(ToolError, match="unknown tool"):
        registry.execute("drop_database", {}, db_path=db_path, allow_writes=True)


def test_invalid_arguments_return_field_errors(registry, db_path):
    with pytest.raises(ToolError, match="deal_id"):
        registry.execute("get_deal", {"deal_id": "1 OR 1=1"}, db_path=db_path, allow_writes=False)


def test_mutating_tool_blocked_without_permission(registry, db_path):
    with pytest.raises(WriteNotPermitted):
        registry.execute(
            "update_deal_stage",
            {"deal_id": "deal_101", "stage": "negotiation", "reason": "customer agreed"},
            db_path=db_path,
            allow_writes=False,
        )
    deal = registry.execute(
        "get_deal", {"deal_id": "deal_101"}, db_path=db_path, allow_writes=False
    )
    assert deal["deal"]["stage"] == "proposal"


def test_update_deal_stage_records_history(registry, db_path):
    out = registry.execute(
        "update_deal_stage",
        {"deal_id": "deal_101", "stage": "negotiation", "reason": "customer agreed on scope"},
        db_path=db_path,
        allow_writes=True,
    )
    assert out == {
        "updated": True,
        "deal_id": "deal_101",
        "from_stage": "proposal",
        "to_stage": "negotiation",
    }
    deal = registry.execute(
        "get_deal", {"deal_id": "deal_101"}, db_path=db_path, allow_writes=False
    )
    assert deal["deal"]["stage"] == "negotiation"
    assert deal["history"][0]["reason"] == "customer agreed on scope"


def test_update_to_invalid_stage_rejected(registry, db_path):
    with pytest.raises(ToolError, match="stage"):
        registry.execute(
            "update_deal_stage",
            {"deal_id": "deal_101", "stage": "won_maybe", "reason": "testing"},
            db_path=db_path,
            allow_writes=True,
        )


def test_pipeline_summary_excludes_closed_from_open_total(registry, db_path):
    out = registry.execute("pipeline_summary", {}, db_path=db_path, allow_writes=False)
    assert out["by_stage"]["closed_won"]["deals"] == 1
    assert out["open_pipeline_brl"] == 48000.0 + 15500.0 + 120000.0 + 260000.0


def test_create_ticket_generates_unguessable_id(registry, db_path):
    out = registry.execute(
        "create_ticket",
        {"account_id": "acc_002", "subject": "Terminal offline since morning", "priority": "high"},
        db_path=db_path,
        allow_writes=True,
    )
    assert out["created"] is True
    assert out["ticket_id"].startswith("tic_") and len(out["ticket_id"]) == 12
    listed = registry.execute(
        "list_open_tickets", {"priority": "high"}, db_path=db_path, allow_writes=False
    )
    assert any(t["id"] == out["ticket_id"] for t in listed["tickets"])


def test_create_ticket_for_unknown_account(registry, db_path):
    out = registry.execute(
        "create_ticket",
        {"account_id": "acc_999", "subject": "Nothing to see here"},
        db_path=db_path,
        allow_writes=True,
    )
    assert out == {"created": False, "reason": "account not found", "account_id": "acc_999"}


def test_open_tickets_ordered_by_urgency(registry, db_path):
    out = registry.execute("list_open_tickets", {}, db_path=db_path, allow_writes=False)
    priorities = [t["priority"] for t in out["tickets"]]
    assert priorities == ["urgent", "high", "low"]
