"""Hybrid retrieval: vector + keyword, fused with Reciprocal Rank Fusion (RRF).

RRF needs no score calibration between the two rankers, which is exactly the problem when
combining cosine similarity with BM25. `k_rrf=60` is the standard constant from the original
paper (Cormack et al., 2009).
"""

from __future__ import annotations

from dataclasses import dataclass

from ops_agent.rag.chunking import Chunk, chunk_text
from ops_agent.rag.embeddings import Embedder
from ops_agent.rag.store import StoredChunk, VectorStore


@dataclass(frozen=True)
class RetrievedPassage:
    chunk_id: str
    doc_id: str
    text: str
    score: float
    source: str
    matched_by: tuple[str, ...]


class HybridRetriever:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        *,
        k_rrf: int = 60,
        candidates_per_ranker: int = 20,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.k_rrf = k_rrf
        self.candidates = candidates_per_ranker

    # --- ingestion ---------------------------------------------------------
    def index_document(
        self, doc_id: str, text: str, *, metadata: dict[str, str] | None = None, **chunk_kw
    ) -> int:
        chunks: list[Chunk] = chunk_text(text, doc_id=doc_id, metadata=metadata, **chunk_kw)
        if not chunks:
            return 0
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.upsert(chunks, vectors)
        return len(chunks)

    # --- retrieval ---------------------------------------------------------
    def retrieve(self, query: str, *, k: int = 5, mode: str = "hybrid") -> list[RetrievedPassage]:
        if mode not in {"hybrid", "vector", "keyword"}:
            raise ValueError("mode must be hybrid, vector or keyword")
        rankings: dict[str, list[StoredChunk]] = {}
        if mode in {"hybrid", "vector"}:
            qv = self.embedder.embed([query])[0]
            rankings["vector"] = self.store.vector_search(qv, self.candidates)
        if mode in {"hybrid", "keyword"}:
            rankings["keyword"] = self.store.keyword_search(query, self.candidates)

        fused: dict[str, float] = {}
        matched: dict[str, set[str]] = {}
        by_id: dict[str, StoredChunk] = {}
        for ranker, results in rankings.items():
            for rank, sc in enumerate(results, start=1):
                fused[sc.chunk_id] = fused.get(sc.chunk_id, 0.0) + 1.0 / (self.k_rrf + rank)
                matched.setdefault(sc.chunk_id, set()).add(ranker)
                by_id.setdefault(sc.chunk_id, sc)

        ordered = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:k]
        out: list[RetrievedPassage] = []
        for cid, score in ordered:
            sc = by_id[cid]
            out.append(
                RetrievedPassage(
                    chunk_id=cid,
                    doc_id=sc.doc_id,
                    text=sc.text,
                    score=round(score, 6),
                    source=sc.metadata.get("source", sc.doc_id),
                    matched_by=tuple(sorted(matched[cid])),
                )
            )
        return out
