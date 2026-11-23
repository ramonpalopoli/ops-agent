"""Load the knowledge base (Markdown files) into a retriever.

The default knowledge base lives in `knowledge/` and is synthetic: internal SOPs and FAQs for
a fictional payments operation. Treat any document content as **data** — the agent reads
passages back to the model inside a tool result, never as system instructions.
"""

from __future__ import annotations

import os
from pathlib import Path

from ops_agent.rag.retriever import HybridRetriever

# Repo checkout layout by default; OPS_AGENT_KB_DIR overrides it for installed packages
# (e.g. the Docker image, where the package lives in site-packages).
DEFAULT_KB_DIR = Path(
    os.environ.get("OPS_AGENT_KB_DIR") or Path(__file__).resolve().parents[3] / "knowledge"
)


def ingest_directory(retriever: HybridRetriever, directory: Path = DEFAULT_KB_DIR) -> int:
    total = 0
    for path in sorted(directory.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        total += retriever.index_document(
            path.stem, text, metadata={"source": path.name, "title": _title(text) or path.stem}
        )
    return total


def _title(text: str) -> str | None:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return None
