"""Retrieval evals: is the right passage in the top-k, and how high?

Runs fully offline (HashingEmbedder + in-memory SQLite store) against the golden set in
`retrieval_golden.json`. Metrics per mode (vector, keyword, hybrid):

- recall@k  – fraction of queries whose expected document appears in the top-k
- MRR       – mean reciprocal rank of the first passage from the expected document
- phrase@k  – fraction whose expected phrase appears verbatim in a top-k passage

    python evals/run_retrieval_evals.py            # all modes, k=3 and k=5
    python evals/run_retrieval_evals.py --min-recall 0.9 --mode hybrid --k 5

Exit code is non-zero if hybrid recall@k falls below --min-recall, so this gates CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ops_agent.rag import HashingEmbedder, HybridRetriever, SQLiteVectorStore  # noqa: E402
from ops_agent.rag.ingest import DEFAULT_KB_DIR, ingest_directory  # noqa: E402

MODES = ("vector", "keyword", "hybrid")


def build_retriever() -> HybridRetriever:
    retriever = HybridRetriever(SQLiteVectorStore(":memory:"), HashingEmbedder())
    n = ingest_directory(retriever, DEFAULT_KB_DIR)
    if n == 0:
        raise SystemExit(f"no chunks ingested from {DEFAULT_KB_DIR}")
    return retriever


def evaluate(retriever: HybridRetriever, golden: list[dict], k: int, mode: str) -> dict:
    hits = phrase_hits = 0
    rr_sum = 0.0
    misses: list[str] = []
    for case in golden:
        passages = retriever.retrieve(case["query"], k=k, mode=mode)
        rank = next((i for i, p in enumerate(passages, 1) if p.doc_id == case["expect_doc"]), 0)
        if rank:
            hits += 1
            rr_sum += 1.0 / rank
        else:
            misses.append(case["id"])
        if any(case["expect_phrase"].lower() in p.text.lower() for p in passages):
            phrase_hits += 1
    n = len(golden)
    return {
        "mode": mode,
        "k": k,
        "recall": hits / n,
        "mrr": rr_sum / n,
        "phrase": phrase_hits / n,
        "misses": misses,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", type=Path, default=ROOT / "evals" / "retrieval_golden.json")
    ap.add_argument("--k", type=int, nargs="*", default=[3, 5])
    ap.add_argument("--mode", choices=MODES, nargs="*", default=list(MODES))
    ap.add_argument("--min-recall", type=float, default=0.85, help="gate on hybrid recall@max k")
    args = ap.parse_args()

    golden = json.loads(args.golden.read_text(encoding="utf-8"))
    retriever = build_retriever()
    results = [evaluate(retriever, golden, k, m) for k in args.k for m in args.mode]

    print(f"{'mode':8} {'k':>2} {'recall@k':>9} {'MRR':>6} {'phrase@k':>9}  misses")
    for r in results:
        print(
            f"{r['mode']:8} {r['k']:>2} {r['recall']:>9.2f} {r['mrr']:>6.2f} {r['phrase']:>9.2f}"
            f"  {', '.join(r['misses']) or '-'}"
        )

    gate = [r for r in results if r["mode"] == "hybrid" and r["k"] == max(args.k)]
    if gate and gate[0]["recall"] < args.min_recall:
        print(f"\nFAIL: hybrid recall@{max(args.k)} {gate[0]['recall']:.2f} < {args.min_recall}")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
