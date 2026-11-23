"""Integration tests for `PgVectorStore` against a real PostgreSQL + pgvector.

Skipped automatically unless `OPS_AGENT_TEST_PG_DSN` points at a reachable database with the
`vector` extension available, so the default `pytest` run stays offline. CI starts a
`pgvector/pgvector` service container and runs `pytest -m pgvector`; locally:

    docker compose up -d db
    OPS_AGENT_TEST_PG_DSN=postgresql://ops:ops@localhost:5432/ops pytest -m pgvector
"""

from __future__ import annotations

import os
import uuid

import pytest

from ops_agent.rag import HashingEmbedder, HybridRetriever, chunk_text
from ops_agent.rag.ingest import DEFAULT_KB_DIR, ingest_directory

pytestmark = pytest.mark.pgvector

DSN = os.environ.get("OPS_AGENT_TEST_PG_DSN", "")
DIM = 256


def _skip_reason() -> str | None:
    if not DSN:
        return "OPS_AGENT_TEST_PG_DSN not set"
    try:
        import psycopg
    except ImportError:
        return "psycopg not installed (pip install -e '.[pg]')"
    try:
        with psycopg.connect(DSN, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
    except Exception as exc:  # noqa: BLE001 - any connection problem means "no database here"
        return f"database not reachable: {type(exc).__name__}"
    return None


_REASON = _skip_reason()
if _REASON:
    pytestmark = [pytest.mark.pgvector, pytest.mark.skip(reason=_REASON)]


@pytest.fixture()
def store():
    from ops_agent.rag.store import PgVectorStore

    table = f"kb_test_{uuid.uuid4().hex[:10]}"
    s = PgVectorStore(DSN, dim=DIM, table=table)
    try:
        yield s
    finally:
        s.drop()
        s.close()


def _index(store, embedder, doc_id: str, text: str) -> int:
    chunks = chunk_text(text, doc_id=doc_id, metadata={"source": f"{doc_id}.md"})
    store.upsert(chunks, embedder.embed([c.text for c in chunks]))
    return len(chunks)


def test_upsert_count_and_idempotency(store):
    emb = HashingEmbedder(dim=DIM)
    n = _index(store, emb, "repasse", "O repasse de eventos ocorre em D+2 após o fechamento.")
    assert n == 1 and store.count() == 1
    # Same chunk id again: updated in place, not duplicated.
    _index(store, emb, "repasse", "O repasse de eventos ocorre em D+3 após o fechamento.")
    assert store.count() == 1
    hit = store.keyword_search("D+3", k=1)
    assert hit and "D+3" in hit[0].text


def test_vector_search_ranks_related_text_first(store):
    emb = HashingEmbedder(dim=DIM)
    _index(store, emb, "repasse", "Prazo de repasse financeiro para eventos: D+2 úteis.")
    _index(store, emb, "terminal", "Terminal sem conexão: reinicie e verifique o chip de dados.")
    (qv,) = emb.embed(["qual o prazo de repasse?"])
    out = store.vector_search(qv, k=2)
    assert [c.doc_id for c in out][0] == "repasse"
    assert out[0].score >= out[1].score
    assert out[0].metadata["source"] == "repasse.md"


def test_keyword_search_uses_tsvector(store):
    emb = HashingEmbedder(dim=DIM)
    _index(store, emb, "repasse", "Prazo de repasse financeiro para eventos: D+2 úteis.")
    _index(store, emb, "terminal", "Terminal sem conexão: reinicie e verifique o chip de dados.")
    out = store.keyword_search("chip", k=5)
    assert [c.doc_id for c in out] == ["terminal"]
    assert store.keyword_search("inexistente", k=5) == []


def test_parameters_are_bound_not_interpolated(store):
    emb = HashingEmbedder(dim=DIM)
    _index(store, emb, "repasse", "Prazo de repasse financeiro.")
    # A classic injection payload must be treated as search text, not SQL.
    assert store.keyword_search("'; DROP TABLE kb_chunks; --", k=5) == []
    assert store.count() == 1


def test_invalid_table_name_rejected():
    from ops_agent.rag.store import PgVectorStore

    with pytest.raises(ValueError):
        PgVectorStore(DSN, dim=DIM, table="kb; DROP TABLE x")


def test_hybrid_retrieval_over_real_knowledge_base(store):
    retriever = HybridRetriever(store, HashingEmbedder(dim=DIM))
    assert ingest_directory(retriever, DEFAULT_KB_DIR) > 0
    out = retriever.retrieve("prazo de repasse para eventos", k=3)
    assert any(p.source == "sop_repasse_financeiro.md" for p in out)
