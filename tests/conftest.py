from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from ops_agent.audit import AuditLog
from ops_agent.config import Settings
from ops_agent.db import init_db
from ops_agent.tools import build_registry


@pytest.fixture()
def db_path(tmp_path: Path) -> Path:
    path = tmp_path / "ops.db"
    init_db(path)
    return path


@pytest.fixture()
def registry():
    return build_registry()


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    # Explicit values so tests never depend on the developer's real environment/.env.
    return Settings(
        ANTHROPIC_API_KEY="test-key-not-real",
        db_path=tmp_path / "ops.db",
        audit_log_path=tmp_path / "audit.jsonl",
        allow_writes=True,
        api_token="x" * 40,
        _env_file=None,
    )


@pytest.fixture()
def audit(tmp_path: Path) -> AuditLog:
    return AuditLog(tmp_path / "audit.jsonl")


# --- Fake Anthropic client ------------------------------------------------
def text_block(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text)


def tool_use_block(name: str, args: dict[str, Any], block_id: str = "tu_1") -> SimpleNamespace:
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=args)


def response(*blocks: SimpleNamespace, stop_reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


class FakeMessages:
    """Scripted stand-in for `anthropic.Anthropic().messages`.

    Each call pops the next scripted response and records the request kwargs so tests can
    assert on what the agent sent (tools, messages, tool_result payloads).
    """

    def __init__(self, scripted: list[SimpleNamespace]) -> None:
        self._scripted = list(scripted)
        self.calls: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        # Snapshot: the agent mutates its `messages` list after the call, like the real
        # SDK the request payload must reflect what was sent at that moment.
        self.calls.append(copy.deepcopy(kwargs))
        if not self._scripted:
            raise AssertionError("FakeMessages ran out of scripted responses")
        return self._scripted.pop(0)
