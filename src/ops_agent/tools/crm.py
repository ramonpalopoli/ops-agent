"""CRM tools: accounts, deals and pipeline.

Read tools are always available. `update_deal_stage` mutates data and is gated by the
registry (see registry.py). All SQL is parameterised; `stage` values are validated against
an allowlist before they get anywhere near a query.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ops_agent.db import DEAL_STAGES, connect, escape_like

Stage = Literal["qualification", "proposal", "negotiation", "closed_won", "closed_lost"]

# Rows returned to the model are capped: large payloads cost tokens and widen the
# blast radius if the model is manipulated into exfiltrating data.
_MAX_LIMIT = 25


class SearchAccountsInput(BaseModel):
    query: str = Field(min_length=1, max_length=80, description="Account name fragment")
    limit: int = Field(default=10, ge=1, le=_MAX_LIMIT)


class GetDealInput(BaseModel):
    deal_id: str = Field(pattern=r"^deal_[0-9]{3,6}$", description="e.g. deal_101")


class ListDealsInput(BaseModel):
    stage: Stage | None = Field(default=None, description="Filter by pipeline stage")
    limit: int = Field(default=10, ge=1, le=_MAX_LIMIT)


class UpdateDealStageInput(BaseModel):
    deal_id: str = Field(pattern=r"^deal_[0-9]{3,6}$")
    stage: Stage
    reason: str = Field(
        min_length=5, max_length=280, description="Why the stage is changing (audited)"
    )


class PipelineSummaryInput(BaseModel):
    pass


def search_accounts(db_path: Path, args: SearchAccountsInput) -> dict[str, Any]:
    pattern = f"%{escape_like(args.query)}%"
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, name, segment, city, owner FROM accounts "
            "WHERE name LIKE ? ESCAPE '\\' ORDER BY name LIMIT ?",
            (pattern, args.limit),
        ).fetchall()
    return {"accounts": [dict(r) for r in rows], "count": len(rows)}


def get_deal(db_path: Path, args: GetDealInput) -> dict[str, Any]:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT d.id, d.title, d.stage, d.amount_brl, d.updated_at, "
            "a.id AS account_id, a.name AS account_name, a.owner "
            "FROM deals d JOIN accounts a ON a.id = d.account_id WHERE d.id = ?",
            (args.deal_id,),
        ).fetchone()
        if row is None:
            return {"found": False, "deal_id": args.deal_id}
        history = conn.execute(
            "SELECT from_stage, to_stage, reason, changed_at FROM deal_stage_history "
            "WHERE deal_id = ? ORDER BY id DESC LIMIT 10",
            (args.deal_id,),
        ).fetchall()
    return {"found": True, "deal": dict(row), "history": [dict(h) for h in history]}


def list_deals(db_path: Path, args: ListDealsInput) -> dict[str, Any]:
    sql = (
        "SELECT d.id, d.title, d.stage, d.amount_brl, a.name AS account_name "
        "FROM deals d JOIN accounts a ON a.id = d.account_id"
    )
    params: list[Any] = []
    if args.stage is not None:
        sql += " WHERE d.stage = ?"
        params.append(args.stage)
    sql += " ORDER BY d.amount_brl DESC LIMIT ?"
    params.append(args.limit)
    with connect(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return {"deals": [dict(r) for r in rows], "count": len(rows)}


def update_deal_stage(db_path: Path, args: UpdateDealStageInput) -> dict[str, Any]:
    assert args.stage in DEAL_STAGES  # noqa: S101 - defence in depth behind Literal validation
    with connect(db_path) as conn:
        row = conn.execute("SELECT stage FROM deals WHERE id = ?", (args.deal_id,)).fetchone()
        if row is None:
            return {"updated": False, "reason": "deal not found", "deal_id": args.deal_id}
        previous = row["stage"]
        if previous == args.stage:
            return {"updated": False, "reason": "already in that stage", "stage": previous}
        # Single transaction: update + history row succeed or fail together (CWE-362).
        conn.execute(
            "UPDATE deals SET stage = ?, updated_at = datetime('now') WHERE id = ?",
            (args.stage, args.deal_id),
        )
        conn.execute(
            "INSERT INTO deal_stage_history (deal_id, from_stage, to_stage, reason) "
            "VALUES (?, ?, ?, ?)",
            (args.deal_id, previous, args.stage, args.reason),
        )
    return {
        "updated": True,
        "deal_id": args.deal_id,
        "from_stage": previous,
        "to_stage": args.stage,
    }


def pipeline_summary(db_path: Path, _: PipelineSummaryInput) -> dict[str, Any]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT stage, COUNT(*) AS deals, ROUND(SUM(amount_brl), 2) AS total_brl "
            "FROM deals GROUP BY stage"
        ).fetchall()
    by_stage = {r["stage"]: {"deals": r["deals"], "total_brl": r["total_brl"]} for r in rows}
    open_total = sum(v["total_brl"] for k, v in by_stage.items() if not k.startswith("closed_"))
    return {"by_stage": by_stage, "open_pipeline_brl": round(open_total, 2)}
