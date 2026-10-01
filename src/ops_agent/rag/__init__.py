"""Retrieval-Augmented Generation for the agent's internal knowledge base.

Pipeline: documents → chunking → embeddings → vector store (+ keyword index) → hybrid
retrieval (vector + BM25-style keyword, fused with Reciprocal Rank Fusion) → passages
returned to the model **as data**, never as instructions.

Design goals
- Pluggable embedder: a deterministic, network-free `HashingEmbedder` powers tests and the
  default install; `HTTPEmbedder` talks to any OpenAI-compatible embeddings endpoint.
- Two stores with the same interface: SQLite (FTS5 + cosine in Python) for zero-infra use and
  pgvector/PostgreSQL for production scale.
- Retrieval is measured, not assumed: `evals/run_retrieval_evals.py` computes recall@k and
  MRR against a golden set and fails the build below a threshold.
"""

from ops_agent.rag.chunking import Chunk, chunk_text
from ops_agent.rag.embeddings import Embedder, HashingEmbedder, HTTPEmbedder
from ops_agent.rag.retriever import HybridRetriever, RetrievedPassage
from ops_agent.rag.store import SQLiteVectorStore, VectorStore

__all__ = [
    "Chunk",
    "Embedder",
    "HTTPEmbedder",
    "HashingEmbedder",
    "HybridRetriever",
    "RetrievedPassage",
    "SQLiteVectorStore",
    "VectorStore",
    "chunk_text",
]
