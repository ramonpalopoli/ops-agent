"""SQLite storage with a small synthetic CRM + support dataset.

Every query in this package uses parameter binding (`?`) — never string formatting —
which is the primary defence against SQL injection (CWE-89). Column and table names are
constants defined here; user input never reaches an identifier position.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

DEAL_STAGES: tuple[str, ...] = (
    "qualification",
    "proposal",
    "negotiation",
    "closed_won",
    "closed_lost",
)
TICKET_PRIORITIES: tuple[str, ...] = ("low", "medium", "high", "urgent")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    segment     TEXT NOT NULL,
    city        TEXT NOT NULL,
    owner       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS deals (
    id          TEXT PRIMARY KEY,
    account_id  TEXT NOT NULL REFERENCES accounts(id),
    title       TEXT NOT NULL,
    stage       TEXT NOT NULL,
    amount_brl  REAL NOT NULL CHECK (amount_brl >= 0),
    updated_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS deal_stage_history (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    deal_id     TEXT NOT NULL REFERENCES deals(id),
    from_stage  TEXT NOT NULL,
    to_stage    TEXT NOT NULL,
    reason      TEXT NOT NULL,
    changed_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE TABLE IF NOT EXISTS tickets (
    id          TEXT PRIMARY KEY,
    account_id  TEXT NOT NULL REFERENCES accounts(id),
    subject     TEXT NOT NULL,
    priority    TEXT NOT NULL,
    status      TEXT NOT NULL DEFAULT 'open',
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

# Synthetic data only. No real companies, people or transactions.
_SEED_ACCOUNTS = [
    ("acc_001", "Aurora Eventos", "events", "São Paulo", "ana"),
    ("acc_002", "Bistrô do Vale", "food_and_beverage", "Campinas", "bruno"),
    ("acc_003", "Festival Horizonte", "events", "Curitiba", "ana"),
    ("acc_004", "Casa Marulho Bar", "food_and_beverage", "Florianópolis", "carla"),
    ("acc_005", "Arena Norte", "venues", "Recife", "bruno"),
]
_SEED_DEALS = [
    ("deal_101", "acc_001", "Cashless para festival de verão", "proposal", 48000.0),
    ("deal_102", "acc_002", "PDV integrado - 3 unidades", "negotiation", 15500.0),
    ("deal_103", "acc_003", "Ingressos + cashless 2027", "qualification", 120000.0),
    ("deal_104", "acc_004", "Renovação anual", "closed_won", 9800.0),
    ("deal_105", "acc_005", "Arena - operação completa", "negotiation", 260000.0),
]
_SEED_TICKETS = [
    ("tic_9001", "acc_002", "Terminal não sincroniza vendas", "high"),
    ("tic_9002", "acc_001", "Dúvida sobre relatório de repasse", "low"),
    ("tic_9003", "acc_005", "Fila de acesso lenta no portão B", "urgent"),
]


def init_db(path: Path) -> None:
    """Create schema and seed data if the database is empty. Idempotent."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with connect(path) as conn:
        conn.executescript(_SCHEMA)
        (count,) = conn.execute("SELECT COUNT(*) FROM accounts").fetchone()
        if count == 0:
            conn.executemany("INSERT INTO accounts VALUES (?, ?, ?, ?, ?)", _SEED_ACCOUNTS)
            conn.executemany(
                "INSERT INTO deals (id, account_id, title, stage, amount_brl) "
                "VALUES (?, ?, ?, ?, ?)",
                _SEED_DEALS,
            )
            conn.executemany(
                "INSERT INTO tickets (id, account_id, subject, priority) VALUES (?, ?, ?, ?)",
                _SEED_TICKETS,
            )


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    """Connection with foreign keys enforced and dict-like rows. Commits on success."""
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def escape_like(value: str) -> str:
    """Escape LIKE wildcards so user text is matched literally (see CWE-89 guidance)."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
