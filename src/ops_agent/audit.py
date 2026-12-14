"""Append-only audit trail of every tool invocation.

Why: an agent that acts on business systems must be reviewable after the fact. Each entry
records who asked (session), what the model tried to do, whether it was allowed, and the
outcome — with obvious PII redacted before it touches disk (CWE-532 / LGPD art. 46).

With `audit_s3_bucket` set, every line is also written to S3 as its own object (no
read-modify-write, so concurrent Lambda instances never clobber each other). If that write
fails the error propagates: an action that cannot be audited fails loudly (fail secure).
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ops_agent.config import Settings
    from ops_agent.usage import RunRecord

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
    kind: str = "tool"
    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    ts: float = field(default_factory=time.time)


class AuditLog:
    def __init__(
        self,
        path: Path,
        *,
        s3_bucket: str | None = None,
        s3_prefix: str = "audit/",
        s3_client: Any = None,
    ) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.s3_bucket = s3_bucket
        self.s3_prefix = s3_prefix
        self._s3 = s3_client

    @classmethod
    def from_settings(cls, settings: Settings) -> AuditLog:
        client = None
        if settings.audit_s3_bucket:
            from ops_agent.rag.embeddings import bedrock_client

            client = bedrock_client("s3", settings.aws_region, settings.aws_profile)
        return cls(
            settings.audit_log_path,
            s3_bucket=settings.audit_s3_bucket,
            s3_prefix=settings.audit_s3_prefix,
            s3_client=client,
        )

    def record(self, event: AuditEvent) -> None:
        payload = asdict(event)
        payload["args"] = redact(payload["args"])
        if payload["error"]:
            payload["error"] = redact(payload["error"])[:500]
        self._append(payload)

    def record_run(self, record: RunRecord) -> None:
        """One line per agent run: tokens, latency, cost. Counts only, no user text."""
        payload = asdict(record)
        if payload.get("error"):
            payload["error"] = redact(payload["error"])[:200]
        self._append(payload)

    def _append(self, payload: dict[str, Any]) -> None:
        line = json.dumps(payload, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if self.s3_bucket and self._s3 is not None:
            # Date-partitioned keys keep listing and lifecycle rules cheap; the uuid makes
            # each key unique without coordination between instances.
            ts = time.gmtime(payload.get("ts") or time.time())
            key = (
                f"{self.s3_prefix}{time.strftime('%Y/%m/%d', ts)}/"
                f"{payload.get('kind', 'tool')}-{uuid.uuid4().hex}.json"
            )
            self._s3.put_object(
                Bucket=self.s3_bucket,
                Key=key,
                Body=line.encode("utf-8"),
                ContentType="application/json",
            )

    def tail(self, limit: int = 50, kind: str | None = "tool") -> list[dict[str, Any]]:
        """Last `limit` events of `kind` ("tool", "run"; None = all). Old lines are tools."""
        if not self.path.exists():
            return []
        with self.path.open("r", encoding="utf-8") as fh:
            events = [json.loads(line) for line in fh if line.strip()]
        if kind is not None:
            events = [e for e in events if e.get("kind", "tool") == kind]
        return events[-limit:]
