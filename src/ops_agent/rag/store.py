"""Vector stores: SQLite (zero infra) and pgvector/PostgreSQL (production), same interface.

Both stores keep the chunk text, its embedding and a keyword index so the retriever can run
vector *and* lexical search and fuse them. All SQL is parameterised (CWE-89); identifiers
are constants.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from ops_agent.rag.chunking import Chunk
from ops_agent.rag.embeddings import cosine


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: str
    doc_id: str
    position: int
    text: str
    metadata: dict[str, str]
    score: float


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None: ...
    def vector_search(self, query_vec: Sequence[float], k: int) -> list[StoredChunk]: ...
    def keyword_search(self, query: str, k: int) -> list[StoredChunk]: ...
    def count(self) -> int: ...


_FTS_TOKEN = re.compile(r"[\wÀ-ÿ]+", re.UNICODE)


def _fts_query(query: str) -> str:
    """Build a safe FTS5 MATCH expression: quoted tokens OR-ed together."""
    toks = [t.lower() for t in _FTS_TOKEN.findall(query)]
    if not toks:
        return '""'
    # Prefix match for longer tokens gives cheap stemming (repasse → repasses, chargeback →
    # chargebacks) without a language-specific tokenizer.
    return " OR ".join(f'"{t}"*' if len(t) >= 4 else f'"{t}"' for t in toks[:32])


class SQLiteVectorStore:
    """Chunks + JSON-encoded vectors in SQLite, with an FTS5 index for lexical search.

    Cosine similarity is computed in Python over all rows: fine for thousands of chunks
    (an internal knowledge base), not for millions — that is what `PgVectorStore` is for.
    """

    _SCHEMA = """
    CREATE TABLE IF NOT EXISTS kb_chunks (
        chunk_id  TEXT PRIMARY KEY,
        doc_id    TEXT NOT NULL,
        position  INTEGER NOT NULL,
        text      TEXT NOT NULL,
        metadata  TEXT NOT NULL,
        embedding TEXT NOT NULL
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(chunk_id UNINDEXED, text);
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path) if path != ":memory:" else path
        if isinstance(self.path, Path):
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(self._SCHEMA)

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        with self._conn:
            for c, v in zip(chunks, vectors, strict=True):
                self._conn.execute("DELETE FROM kb_fts WHERE chunk_id = ?", (c.chunk_id,))
                self._conn.execute(
                    "INSERT OR REPLACE INTO kb_chunks "
                    "(chunk_id, doc_id, position, text, metadata, embedding) "
                    "VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.position,
                        c.text,
                        json.dumps(c.metadata, ensure_ascii=False),
                        json.dumps(list(map(float, v))),
                    ),
                )
                self._conn.execute(
                    "INSERT INTO kb_fts (chunk_id, text) VALUES (?, ?)", (c.chunk_id, c.text)
                )

    def count(self) -> int:
        (n,) = self._conn.execute("SELECT COUNT(*) FROM kb_chunks").fetchone()
        return int(n)

    def _row(self, r: sqlite3.Row, score: float) -> StoredChunk:
        return StoredChunk(
            chunk_id=r["chunk_id"],
            doc_id=r["doc_id"],
            position=r["position"],
            text=r["text"],
            metadata=json.loads(r["metadata"]),
            score=score,
        )

    def vector_search(self, query_vec: Sequence[float], k: int) -> list[StoredChunk]:
        rows = self._conn.execute(
            "SELECT chunk_id, doc_id, position, text, metadata, embedding FROM kb_chunks"
        ).fetchall()
        scored = [(cosine(list(query_vec), json.loads(r["embedding"])), r) for r in rows]
        scored.sort(key=lambda t: t[0], reverse=True)
        return [self._row(r, s) for s, r in scored[:k]]

    def keyword_search(self, query: str, k: int) -> list[StoredChunk]:
        rows = self._conn.execute(
            "SELECT c.chunk_id, c.doc_id, c.position, c.text, c.metadata, bm25(kb_fts) AS rank "
            "FROM kb_fts JOIN kb_chunks c ON c.chunk_id = kb_fts.chunk_id "
            "WHERE kb_fts MATCH ? ORDER BY rank LIMIT ?",
            (_fts_query(query), k),
        ).fetchall()
        # bm25() returns lower-is-better; expose a positive score for consistency.
        return [self._row(r, -float(r["rank"])) for r in rows]

    def close(self) -> None:
        self._conn.close()


class PgVectorStore:
    """PostgreSQL + pgvector store. Requires `psycopg[binary]` and the `vector` extension.

    Vector similarity uses the cosine operator (`<=>`), lexical search uses `tsvector`/`ts_rank`.
    The table name is validated against a strict identifier regex at construction time (the
    only f-string interpolation in the SQL below); every value is bound as a parameter.
    """

    def __init__(self, dsn: str, dim: int, table: str = "kb_chunks") -> None:
        import psycopg  # optional dependency

        if not re.fullmatch(r"[a-z_][a-z0-9_]*", table):
            raise ValueError("invalid table name")
        self._table = table
        self._dim = dim
        # autocommit + explicit transaction() blocks: in psycopg 3 `with conn:` *closes* the
        # connection on exit, so it must not be used as a transaction scope here.
        self._conn = psycopg.connect(dsn, autocommit=True)
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {table} (
                    chunk_id  TEXT PRIMARY KEY,
                    doc_id    TEXT NOT NULL,
                    position  INTEGER NOT NULL,
                    text      TEXT NOT NULL,
                    metadata  JSONB NOT NULL,
                    embedding vector({int(dim)}) NOT NULL,
                    tsv       tsvector GENERATED ALWAYS AS (to_tsvector('simple', text)) STORED
                )
                """
            )
            cur.execute(f"CREATE INDEX IF NOT EXISTS {table}_tsv_idx ON {table} USING gin(tsv)")

    @staticmethod
    def _vec_literal(v: Iterable[float]) -> str:
        return "[" + ",".join(f"{float(x):.8f}" for x in v) + "]"

    def upsert(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        with self._conn.transaction(), self._conn.cursor() as cur:
            for c, v in zip(chunks, vectors, strict=True):
                cur.execute(
                    f"INSERT INTO {self._table} "  # noqa: S608 - identifier validated in __init__
                    "(chunk_id, doc_id, position, text, metadata, embedding) "
                    "VALUES (%s, %s, %s, %s, %s::jsonb, %s::vector) "
                    "ON CONFLICT (chunk_id) DO UPDATE SET text = EXCLUDED.text, "
                    "metadata = EXCLUDED.metadata, embedding = EXCLUDED.embedding",
                    (
                        c.chunk_id,
                        c.doc_id,
                        c.position,
                        c.text,
                        json.dumps(c.metadata),
                        self._vec_literal(v),
                    ),
                )

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {self._table}")  # noqa: S608
            return int(cur.fetchone()[0])

    def _rows(self, rows: list[tuple[Any, ...]]) -> list[StoredChunk]:
        return [
            StoredChunk(
                chunk_id=r[0],
                doc_id=r[1],
                position=r[2],
                text=r[3],
                metadata=dict(r[4]),
                score=float(r[5]),
            )
            for r in rows
        ]

    def vector_search(self, query_vec: Sequence[float], k: int) -> list[StoredChunk]:
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT chunk_id, doc_id, position, text, metadata, "  # noqa: S608
                f"1 - (embedding <=> %s::vector) AS score FROM {self._table} "
                "ORDER BY embedding <=> %s::vector LIMIT %s",
                (self._vec_literal(query_vec), self._vec_literal(query_vec), k),
            )
            return self._rows(cur.fetchall())

    def drop(self) -> None:
        """Drop the table (tests and re-indexing). Identifier validated in __init__."""
        with self._conn.transaction(), self._conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {self._table}")

    def close(self) -> None:
        self._conn.close()

    def keyword_search(self, query: str, k: int) -> list[StoredChunk]:
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT chunk_id, doc_id, position, text, metadata, "  # noqa: S608
                f"ts_rank(tsv, plainto_tsquery('simple', %s)) AS score FROM {self._table} "
                "WHERE tsv @@ plainto_tsquery('simple', %s) ORDER BY score DESC LIMIT %s",
                (query, query, k),
            )
            return self._rows(cur.fetchall())
