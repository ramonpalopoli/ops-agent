"""Support-ticket tools."""

from __future__ import annotations

import secrets
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ops_agent.db import connect

Priority = Literal["low", "medium", "high", "urgent"]
_MAX_LIMIT = 25


class ListOpenTicketsInput(BaseModel):
    priority: Priority | None = Field(default=None, description="Filter by priority")
    limit: int = Field(default=10, ge=1, le=_MAX_LIMIT)


class CreateTicketInput(BaseModel):
    account_id: str = Field(pattern=r"^acc_[0-9]{3,6}$", description="e.g. acc_002")
    subject: str = Field(min_length=5, max_length=140)
    priority: Priority = "medium"


def list_open_tickets(db_path: Path, args: ListOpenTicketsInput) -> dict[str, Any]:
    sql = (
        "SELECT t.id, t.subject, t.priority, t.created_at, a.name AS account_name "
        "FROM tickets t JOIN accounts a ON a.id = t.account_id WHERE t.status = 'open'"
    )
    params: list[Any] = []
    if args.priority is not None:
        sql += " AND t.priority = ?"
        params.append(args.priority)
    # Priority order is a fixed CASE expression, not user input (ORDER BY cannot be bound).
    sql += (
        " ORDER BY CASE t.priority WHEN 'urgent' THEN 0 WHEN 'high' THEN 1 "
        "WHEN 'medium' THEN 2 ELSE 3 END, t.created_at LIMIT ?"
    )
    params.append(args.limit)
    with connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return {"tickets": [dict(r) for r in rows], "count": len(rows)}


def create_ticket(db_path: Path, args: CreateTicketInput) -> dict[str, Any]:
    # Non-sequential, unguessable id (CWE-639 / IDOR hardening).
    ticket_id = f"tic_{secrets.token_hex(4)}"
    with connect(db_path) as conn:
        exists = conn.execute("SELECT 1 FROM accounts WHERE id = ?", (args.account_id,)).fetchone()
        if exists is None:
            return {"created": False, "reason": "account not found", "account_id": args.account_id}
        conn.execute(
            "INSERT INTO tickets (id, account_id, subject, priority) VALUES (?, ?, ?, ?)",
            (ticket_id, args.account_id, args.subject, args.priority),
        )
    return {"created": True, "ticket_id": ticket_id, "priority": args.priority}
