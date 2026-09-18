"""Append-only audit trail of every tool invocation.

Why: an agent that acts on business systems must be reviewable after the fact. Each entry
records who asked (session), what the model tried to do, whether it was allowed, and the
outcome — with obvious PII redacted before it touches disk (CWE-532 / LGPD art. 46).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_PHONE = re.compile(r"(?<!\d)(?:\+?55\s?)?\(?\d{2}\)?\s?\d{4,5}-?\d{4}(?!\d)")
_CPF = re.compile(r"(?<!\d)\d{3}\.?\d{3}\.?\d{3}-?\d{2}(?!\d)")


def redact(value: Any) -> Any:
    """Recursively mask e-mails, BR phone numbers and CPF-shaped numbers."""
    if isinstance(value, str):
        value = _EMAIL.sub("[email]", value)
        value = _CPF.sub("[cpf]", value)
        return _PHONE.sub("[phone]", value)
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


@dataclass
class AuditEvent:
    session_id: str
    tool: str
    args: dict[str, Any]
    allowed: bool
    ok: bool
    mutates: bool
    duration_ms: int
    error: str | None = None
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = field(default_factory=time.time)


class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: AuditEvent) -> None:
        payload = asdict(event)
        payload["args"] = redact(payload["args"])
        if payload["error"]:
            payload["error"] = redact(payload["error"])[:500]
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def tail(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as fh:
            lines = fh.readlines()[-limit:]
        return [json.loads(line) for line in lines if line.strip()]
