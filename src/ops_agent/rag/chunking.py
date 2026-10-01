"""Chunking: split documents into overlapping, paragraph-aware passages.

Why not fixed-size windows? Cutting mid-sentence hurts both embedding quality and the
readability of what the model sees. We pack whole paragraphs (then sentences) up to
`max_chars`, and carry `overlap_chars` of trailing context into the next chunk so facts
that straddle a boundary are still retrievable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_PARA_SPLIT = re.compile(r"\n\s*\n")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    position: int
    metadata: dict[str, str] = field(default_factory=dict)


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces: list[str] = []
    buf = ""
    for sent in _SENT_SPLIT.split(paragraph):
        if not sent:
            continue
        if len(sent) > max_chars:  # pathological sentence: hard wrap
            if buf:
                pieces.append(buf)
                buf = ""
            pieces.extend(sent[i : i + max_chars] for i in range(0, len(sent), max_chars))
            continue
        candidate = f"{buf} {sent}".strip() if buf else sent
        if len(candidate) > max_chars:
            pieces.append(buf)
            buf = sent
        else:
            buf = candidate
    if buf:
        pieces.append(buf)
    return pieces


def chunk_text(
    text: str,
    *,
    doc_id: str,
    max_chars: int = 700,
    overlap_chars: int = 120,
    metadata: dict[str, str] | None = None,
) -> list[Chunk]:
    """Split `text` into chunks of at most `max_chars`, paragraph-aware, with overlap."""
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be >= 0 and smaller than max_chars")

    units: list[str] = []
    for para in _PARA_SPLIT.split(text.strip()):
        para = " ".join(para.split())
        if para:
            units.extend(_split_long(para, max_chars))

    chunks: list[Chunk] = []
    buf = ""
    for unit in units:
        candidate = f"{buf}\n\n{unit}" if buf else unit
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        if buf:
            chunks.append(_mk(doc_id, len(chunks), buf, metadata))
            tail = buf[-overlap_chars:] if overlap_chars else ""
            buf = f"{tail}\n\n{unit}".strip() if tail else unit
            if len(buf) > max_chars:  # overlap pushed us over: drop the overlap
                buf = unit
        else:
            buf = unit
    if buf:
        chunks.append(_mk(doc_id, len(chunks), buf, metadata))
    return chunks


def _mk(doc_id: str, position: int, text: str, metadata: dict[str, str] | None) -> Chunk:
    return Chunk(
        doc_id=doc_id,
        chunk_id=f"{doc_id}#{position}",
        text=text,
        position=position,
        metadata=dict(metadata or {}),
    )
