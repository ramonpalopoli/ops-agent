from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from ops_agent import api as api_module
from ops_agent.agent import Agent
from ops_agent.db import init_db
from tests.conftest import FakeMessages, response, text_block, tool_use_block

TOKEN = "x" * 40


@pytest.fixture()
def client(settings, audit, monkeypatch):
    # Route the API at the test settings (token, paths) instead of the process environment.
    monkeypatch.setattr(api_module, "get_settings", lambda: settings)
    init_db(settings.db_path)

    def agent_provider() -> Agent:
        llm = FakeMessages(
            [
                response(tool_use_block("pipeline_summary", {}), stop_reason="tool_use"),
                response(text_block("Open pipeline is R$ 443.500,00.")),
            ]
        )
        return Agent(llm, settings=settings, audit=audit, db_path=settings.db_path)

    app = api_module.create_app(agent_provider)
    return TestClient(app, raise_server_exceptions=False)


def test_health_is_public(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.headers["X-Content-Type-Options"] == "nosniff"
    assert r.headers["X-Frame-Options"] == "DENY"


@pytest.mark.parametrize(
    "headers",
    [{}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic abc"}],
)
def test_chat_requires_valid_bearer(client, headers):
    r = client.post("/v1/chat", json={"message": "hi"}, headers=headers)
    assert r.status_code == 401
    assert r.json() == {"detail": "unauthorized"}


def test_chat_happy_path(client):
    r = client.post(
        "/v1/chat",
        json={"message": "How big is the open pipeline?"},
        headers={"Authorization": f"Bearer {TOKEN}"},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("Open pipeline")
    assert body["tool_calls"] == [
        {
            "name": "pipeline_summary",
            "ok": True,
            "error": None,
            "duration_ms": body["tool_calls"][0]["duration_ms"],
        }
    ]
    assert body["iterations"] == 2


def test_chat_rejects_oversized_message(client):
    r = client.post(
        "/v1/chat",
        json={"message": "x" * 4001},
        headers={"Authorization": f"Bearer {TOKEN}"},
    )
    assert r.status_code == 422


def test_audit_endpoint_returns_events(client):
    client.post(
        "/v1/chat", json={"message": "pipeline?"}, headers={"Authorization": f"Bearer {TOKEN}"}
    )
    r = client.get("/v1/audit?limit=5", headers={"Authorization": f"Bearer {TOKEN}"})
    assert r.status_code == 200
    events = r.json()["events"]
    assert events and events[-1]["tool"] == "pipeline_summary"
